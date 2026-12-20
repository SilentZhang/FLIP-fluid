#include "flip_solver_3d.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace {

float rand01_3d() {
    return static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX);
}

// Stable per-particle/per-cell jitter. Density relaxation uses this to break
// the symmetry of "all overcrowded particles flee to the single emptiest
// neighbour", which otherwise makes the whole clump jump in lockstep.
inline float relaxJitter(std::size_t idx, int i, int j, int k) {
    unsigned int h = static_cast<unsigned int>(idx) * 73856093u ^
                     static_cast<unsigned int>(i) * 19349663u ^
                     static_cast<unsigned int>(j) * 83492791u ^
                     static_cast<unsigned int>(k) * 12582917u;
    h ^= h >> 13;
    h *= 1274126177u;
    h ^= h >> 16;
    return static_cast<float>(h & 0xffffu) / 65535.0f;
}

} // namespace

FlipSolver3D::FlipSolver3D(int n, int particleCount)
    : m_n(n),
      m_h(1.0f),
      m_flipRatio(0.82f),
      m_particles(static_cast<std::size_t>(particleCount)),
      m_u(static_cast<std::size_t>((n + 1) * n * n), 0.0f),
      m_v(static_cast<std::size_t>(n * (n + 1) * n), 0.0f),
      m_w(static_cast<std::size_t>(n * n * (n + 1)), 0.0f),
      m_uPrev(static_cast<std::size_t>((n + 1) * n * n), 0.0f),
      m_vPrev(static_cast<std::size_t>(n * (n + 1) * n), 0.0f),
      m_wPrev(static_cast<std::size_t>(n * n * (n + 1)), 0.0f),
      m_uw(static_cast<std::size_t>((n + 1) * n * n), 0.0f),
      m_vw(static_cast<std::size_t>(n * (n + 1) * n), 0.0f),
      m_ww(static_cast<std::size_t>(n * n * (n + 1)), 0.0f),
      m_p(static_cast<std::size_t>(n * n * n), 0.0f),
      m_div(static_cast<std::size_t>(n * n * n), 0.0f),
      m_fluid(static_cast<std::size_t>(n * n * n), 0),
      m_count(static_cast<std::size_t>(n * n * n), 0) {
    reset();
}

FlipSolver3D::~FlipSolver3D() = default;

void FlipSolver3D::reset() {
    const float n = static_cast<float>(m_n);
    // Seed the liquid as a shallow pool in the lower part of the cube so a
    // free surface forms immediately under gravity, with jitter on all axes.
    for (std::size_t idx = 0; idx < m_particles.size(); ++idx) {
        Particle3D& pt = m_particles[idx];
        pt.x = 1.0f + rand01_3d() * (n - 2.0f);
        pt.y = 1.0f + rand01_3d() * (n * 0.45f);
        pt.z = 1.0f + rand01_3d() * (n - 2.0f);
        pt.vx = pt.vy = pt.vz = 0.0f;
    }
    clearGrid();
    std::fill(m_p.begin(), m_p.end(), 0.0f);
    std::fill(m_div.begin(), m_div.end(), 0.0f);
}

void FlipSolver3D::constrainToBox(Particle3D& pt) const {
    const float lo = 0.05f;
    const float hi = static_cast<float>(m_n) - 0.05f;
    if (pt.x < lo) { pt.x = lo; if (pt.vx < 0.0f) pt.vx = -pt.vx * 0.3f; }
    if (pt.x > hi) { pt.x = hi; if (pt.vx > 0.0f) pt.vx = -pt.vx * 0.3f; }
    if (pt.y < lo) { pt.y = lo; if (pt.vy < 0.0f) pt.vy = -pt.vy * 0.3f; }
    if (pt.y > hi) { pt.y = hi; if (pt.vy > 0.0f) pt.vy = -pt.vy * 0.3f; }
    if (pt.z < lo) { pt.z = lo; if (pt.vz < 0.0f) pt.vz = -pt.vz * 0.3f; }
    if (pt.z > hi) { pt.z = hi; if (pt.vz > 0.0f) pt.vz = -pt.vz * 0.3f; }
}

void FlipSolver3D::clearGrid() {
    std::fill(m_u.begin(), m_u.end(), 0.0f);
    std::fill(m_v.begin(), m_v.end(), 0.0f);
    std::fill(m_w.begin(), m_w.end(), 0.0f);
    std::fill(m_uw.begin(), m_uw.end(), 0.0f);
    std::fill(m_vw.begin(), m_vw.end(), 0.0f);
    std::fill(m_ww.begin(), m_ww.end(), 0.0f);
    std::fill(m_div.begin(), m_div.end(), 0.0f);
    // m_p kept across frames as a warm start; air cells zeroed in project().
}

void FlipSolver3D::markFluidCells() {
    std::fill(m_fluid.begin(), m_fluid.end(), 0);
    for (const Particle3D& pt : m_particles) {
        int i = static_cast<int>(std::floor(pt.x));
        int j = static_cast<int>(std::floor(pt.y));
        int k = static_cast<int>(std::floor(pt.z));
        i = std::max(0, std::min(m_n - 1, i));
        j = std::max(0, std::min(m_n - 1, j));
        k = std::max(0, std::min(m_n - 1, k));
        m_fluid[pIdx(i, j, k)] = 1;
    }
    // One dilation pass (6-neighbour) keeps the pressure region connected
    // across sparsely populated cells so a hydrostatic column can build up.
    std::vector<unsigned char> dilated = m_fluid;
    for (int k = 0; k < m_n; ++k) {
        for (int j = 0; j < m_n; ++j) {
            for (int i = 0; i < m_n; ++i) {
                if (!m_fluid[pIdx(i, j, k)]) continue;
                if (i > 0) dilated[pIdx(i - 1, j, k)] = 1;
                if (i < m_n - 1) dilated[pIdx(i + 1, j, k)] = 1;
                if (j > 0) dilated[pIdx(i, j - 1, k)] = 1;
                if (j < m_n - 1) dilated[pIdx(i, j + 1, k)] = 1;
                if (k > 0) dilated[pIdx(i, j, k - 1)] = 1;
                if (k < m_n - 1) dilated[pIdx(i, j, k + 1)] = 1;
            }
        }
    }
    m_fluid.swap(dilated);
}

void FlipSolver3D::particlesToGrid() {
    for (const Particle3D& pt : m_particles) {
        const float px = pt.x, py = pt.y, pz = pt.z;

        // u-faces at (i, j+0.5, k+0.5)
        {
            const int i0 = static_cast<int>(std::floor(px));
            const int j0 = static_cast<int>(std::floor(py - 0.5f));
            const int k0 = static_cast<int>(std::floor(pz - 0.5f));
            const float fx = px - i0;
            const float fy = (py - 0.5f) - j0;
            const float fz = (pz - 0.5f) - k0;
            for (int dk = 0; dk < 2; ++dk) {
                for (int dj = 0; dj < 2; ++dj) {
                    for (int di = 0; di < 2; ++di) {
                        const int ii = i0 + di, jj = j0 + dj, kk = k0 + dk;
                        if (ii < 0 || ii > m_n || jj < 0 || jj >= m_n || kk < 0 || kk >= m_n) continue;
                        const float w = (di ? fx : 1.0f - fx) * (dj ? fy : 1.0f - fy) * (dk ? fz : 1.0f - fz);
                        const int id = uIdx(ii, jj, kk);
                        m_u[id] += pt.vx * w;
                        m_uw[id] += w;
                    }
                }
            }
        }
        // v-faces at (i+0.5, j, k+0.5)
        {
            const int i0 = static_cast<int>(std::floor(px - 0.5f));
            const int j0 = static_cast<int>(std::floor(py));
            const int k0 = static_cast<int>(std::floor(pz - 0.5f));
            const float fx = (px - 0.5f) - i0;
            const float fy = py - j0;
            const float fz = (pz - 0.5f) - k0;
            for (int dk = 0; dk < 2; ++dk) {
                for (int dj = 0; dj < 2; ++dj) {
                    for (int di = 0; di < 2; ++di) {
                        const int ii = i0 + di, jj = j0 + dj, kk = k0 + dk;
                        if (ii < 0 || ii >= m_n || jj < 0 || jj > m_n || kk < 0 || kk >= m_n) continue;
                        const float w = (di ? fx : 1.0f - fx) * (dj ? fy : 1.0f - fy) * (dk ? fz : 1.0f - fz);
                        const int id = vIdx(ii, jj, kk);
                        m_v[id] += pt.vy * w;
                        m_vw[id] += w;
                    }
                }
            }
        }
        // w-faces at (i+0.5, j+0.5, k)
        {
            const int i0 = static_cast<int>(std::floor(px - 0.5f));
            const int j0 = static_cast<int>(std::floor(py - 0.5f));
            const int k0 = static_cast<int>(std::floor(pz));
            const float fx = (px - 0.5f) - i0;
            const float fy = (py - 0.5f) - j0;
            const float fz = pz - k0;
            for (int dk = 0; dk < 2; ++dk) {
                for (int dj = 0; dj < 2; ++dj) {
                    for (int di = 0; di < 2; ++di) {
                        const int ii = i0 + di, jj = j0 + dj, kk = k0 + dk;
                        if (ii < 0 || ii >= m_n || jj < 0 || jj >= m_n || kk < 0 || kk > m_n) continue;
                        const float w = (di ? fx : 1.0f - fx) * (dj ? fy : 1.0f - fy) * (dk ? fz : 1.0f - fz);
                        const int id = wIdx(ii, jj, kk);
                        m_w[id] += pt.vz * w;
                        m_ww[id] += w;
                    }
                }
            }
        }
    }

    // Normalise velocities, snapshot for the FLIP delta.
    for (std::size_t idx = 0; idx < m_u.size(); ++idx) {
        if (m_uw[idx] > 1e-6f) m_u[idx] /= m_uw[idx];
    }
    for (std::size_t idx = 0; idx < m_v.size(); ++idx) {
        if (m_vw[idx] > 1e-6f) m_v[idx] /= m_vw[idx];
    }
    for (std::size_t idx = 0; idx < m_w.size(); ++idx) {
        if (m_ww[idx] > 1e-6f) m_w[idx] /= m_ww[idx];
    }
    m_uPrev = m_u;
    m_vPrev = m_v;
    m_wPrev = m_w;
}

void FlipSolver3D::applyForces(float gx, float gy, float gz, float dt) {
    // Gravity only on faces adjacent to fluid, so a real free surface forms.
    for (int k = 0; k < m_n; ++k) {
        for (int j = 0; j < m_n; ++j) {
            for (int i = 1; i < m_n; ++i) {
                if (m_fluid[pIdx(i - 1, j, k)] || m_fluid[pIdx(i, j, k)]) {
                    m_u[uIdx(i, j, k)] += gx * dt;
                }
            }
        }
    }
    for (int k = 0; k < m_n; ++k) {
        for (int j = 1; j < m_n; ++j) {
            for (int i = 0; i < m_n; ++i) {
                if (m_fluid[pIdx(i, j - 1, k)] || m_fluid[pIdx(i, j, k)]) {
                    m_v[vIdx(i, j, k)] += gy * dt;
                }
            }
        }
    }
    for (int k = 1; k < m_n; ++k) {
        for (int j = 0; j < m_n; ++j) {
            for (int i = 0; i < m_n; ++i) {
                if (m_fluid[pIdx(i, j, k - 1)] || m_fluid[pIdx(i, j, k)]) {
                    m_w[wIdx(i, j, k)] += gz * dt;
                }
            }
        }
    }
}

void FlipSolver3D::project(int iterations) {
    const int n = m_n;
    // Solid box walls: zero normal velocity on all six boundary face sets.
    for (int k = 0; k < n; ++k) {
        for (int j = 0; j < n; ++j) {
            m_u[uIdx(0, j, k)] = 0.0f;
            m_u[uIdx(n, j, k)] = 0.0f;
        }
    }
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
            m_v[vIdx(i, 0, k)] = 0.0f;
            m_v[vIdx(i, n, k)] = 0.0f;
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            m_w[wIdx(i, j, 0)] = 0.0f;
            m_w[wIdx(i, j, n)] = 0.0f;
        }
    }

    // Divergence on fluid cells.
    for (int k = 0; k < n; ++k) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const int c = pIdx(i, j, k);
                if (!m_fluid[c]) { m_div[c] = 0.0f; continue; }
                m_div[c] = (m_u[uIdx(i + 1, j, k)] - m_u[uIdx(i, j, k)] +
                            m_v[vIdx(i, j + 1, k)] - m_v[vIdx(i, j, k)] +
                            m_w[wIdx(i, j, k + 1)] - m_w[wIdx(i, j, k)]) / m_h;
            }
        }
    }

    // Free-surface pressure solve. Air cells p=0 (Dirichlet); the six box
    // walls are mirrored Neumann (neighbour pressure = own pressure).
    for (std::size_t c = 0; c < m_p.size(); ++c) {
        if (!m_fluid[c]) m_p[c] = 0.0f;
    }

    auto neighbourPressure = [&](int i, int j, int k, float self) -> float {
        if (i < 0 || i >= n || j < 0 || j >= n || k < 0 || k >= n) return self; // wall
        const int c = pIdx(i, j, k);
        if (!m_fluid[c]) return 0.0f; // air: free surface
        return m_p[c];
    };

    const float h2 = m_h * m_h;
    const float omega = 1.7f;
    const float inv6 = 1.0f / 6.0f;
    for (int it = 0; it < iterations; ++it) {
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const int c = pIdx(i, j, k);
                    if (!m_fluid[c]) continue;
                    const float self = m_p[c];
                    const float sum =
                        neighbourPressure(i - 1, j, k, self) +
                        neighbourPressure(i + 1, j, k, self) +
                        neighbourPressure(i, j - 1, k, self) +
                        neighbourPressure(i, j + 1, k, self) +
                        neighbourPressure(i, j, k - 1, self) +
                        neighbourPressure(i, j, k + 1, self);
                    const float target = (sum - m_div[c] * h2) * inv6;
                    m_p[c] = self + omega * (target - self);
                }
            }
        }
    }

    // Subtract pressure gradient on fluid-adjacent faces.
    for (int k = 0; k < n; ++k) {
        for (int j = 0; j < n; ++j) {
            for (int i = 1; i < n; ++i) {
                const bool fl = m_fluid[pIdx(i - 1, j, k)] != 0;
                const bool fr = m_fluid[pIdx(i, j, k)] != 0;
                if (!fl && !fr) continue;
                const float pL = fl ? m_p[pIdx(i - 1, j, k)] : 0.0f;
                const float pR = fr ? m_p[pIdx(i, j, k)] : 0.0f;
                m_u[uIdx(i, j, k)] -= (pR - pL) / m_h;
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        for (int j = 1; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const bool fb = m_fluid[pIdx(i, j - 1, k)] != 0;
                const bool ft = m_fluid[pIdx(i, j, k)] != 0;
                if (!fb && !ft) continue;
                const float pB = fb ? m_p[pIdx(i, j - 1, k)] : 0.0f;
                const float pT = ft ? m_p[pIdx(i, j, k)] : 0.0f;
                m_v[vIdx(i, j, k)] -= (pT - pB) / m_h;
            }
        }
    }
    for (int k = 1; k < n; ++k) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const bool fk0 = m_fluid[pIdx(i, j, k - 1)] != 0;
                const bool fk1 = m_fluid[pIdx(i, j, k)] != 0;
                if (!fk0 && !fk1) continue;
                const float p0 = fk0 ? m_p[pIdx(i, j, k - 1)] : 0.0f;
                const float p1 = fk1 ? m_p[pIdx(i, j, k)] : 0.0f;
                m_w[wIdx(i, j, k)] -= (p1 - p0) / m_h;
            }
        }
    }
}

void FlipSolver3D::gridToParticles(float flipRatio) {
    // Inline trilinear samplers for each face orientation.
    auto sampleU = [&](const std::vector<float>& f, float px, float py, float pz) -> float {
        const int i0 = static_cast<int>(std::floor(px));
        const int j0 = static_cast<int>(std::floor(py - 0.5f));
        const int k0 = static_cast<int>(std::floor(pz - 0.5f));
        const float fx = px - i0, fy = (py - 0.5f) - j0, fz = (pz - 0.5f) - k0;
        float r = 0.0f;
        for (int dk = 0; dk < 2; ++dk) for (int dj = 0; dj < 2; ++dj) for (int di = 0; di < 2; ++di) {
            const int ii = i0 + di, jj = j0 + dj, kk = k0 + dk;
            if (ii < 0 || ii > m_n || jj < 0 || jj >= m_n || kk < 0 || kk >= m_n) continue;
            const float w = (di ? fx : 1.0f - fx) * (dj ? fy : 1.0f - fy) * (dk ? fz : 1.0f - fz);
            r += f[uIdx(ii, jj, kk)] * w;
        }
        return r;
    };
    auto sampleV = [&](const std::vector<float>& f, float px, float py, float pz) -> float {
        const int i0 = static_cast<int>(std::floor(px - 0.5f));
        const int j0 = static_cast<int>(std::floor(py));
        const int k0 = static_cast<int>(std::floor(pz - 0.5f));
        const float fx = (px - 0.5f) - i0, fy = py - j0, fz = (pz - 0.5f) - k0;
        float r = 0.0f;
        for (int dk = 0; dk < 2; ++dk) for (int dj = 0; dj < 2; ++dj) for (int di = 0; di < 2; ++di) {
            const int ii = i0 + di, jj = j0 + dj, kk = k0 + dk;
            if (ii < 0 || ii >= m_n || jj < 0 || jj > m_n || kk < 0 || kk >= m_n) continue;
            const float w = (di ? fx : 1.0f - fx) * (dj ? fy : 1.0f - fy) * (dk ? fz : 1.0f - fz);
            r += f[vIdx(ii, jj, kk)] * w;
        }
        return r;
    };
    auto sampleW = [&](const std::vector<float>& f, float px, float py, float pz) -> float {
        const int i0 = static_cast<int>(std::floor(px - 0.5f));
        const int j0 = static_cast<int>(std::floor(py - 0.5f));
        const int k0 = static_cast<int>(std::floor(pz));
        const float fx = (px - 0.5f) - i0, fy = (py - 0.5f) - j0, fz = pz - k0;
        float r = 0.0f;
        for (int dk = 0; dk < 2; ++dk) for (int dj = 0; dj < 2; ++dj) for (int di = 0; di < 2; ++di) {
            const int ii = i0 + di, jj = j0 + dj, kk = k0 + dk;
            if (ii < 0 || ii >= m_n || jj < 0 || jj >= m_n || kk < 0 || kk > m_n) continue;
            const float w = (di ? fx : 1.0f - fx) * (dj ? fy : 1.0f - fy) * (dk ? fz : 1.0f - fz);
            r += f[wIdx(ii, jj, kk)] * w;
        }
        return r;
    };

    for (Particle3D& pt : m_particles) {
        const float oldVx = pt.vx, oldVy = pt.vy, oldVz = pt.vz;
        const float newU = sampleU(m_u, pt.x, pt.y, pt.z);
        const float oldU = sampleU(m_uPrev, pt.x, pt.y, pt.z);
        const float newV = sampleV(m_v, pt.x, pt.y, pt.z);
        const float oldV = sampleV(m_vPrev, pt.x, pt.y, pt.z);
        const float newW = sampleW(m_w, pt.x, pt.y, pt.z);
        const float oldW = sampleW(m_wPrev, pt.x, pt.y, pt.z);

        const float flipX = oldVx + (newU - oldU);
        const float flipY = oldVy + (newV - oldV);
        const float flipZ = oldVz + (newW - oldW);
        pt.vx = (1.0f - flipRatio) * newU + flipRatio * flipX;
        pt.vy = (1.0f - flipRatio) * newV + flipRatio * flipY;
        pt.vz = (1.0f - flipRatio) * newW + flipRatio * flipZ;
    }
}

void FlipSolver3D::relaxParticles() {
    // Push particles out of overcrowded cells so the liquid spreads into a
    // stable volume instead of packing into a few cells. Two details matter:
    //  (1) the destination is chosen with a per-particle jitter so all the
    //      overfull particles in one cell don't flee to the SAME neighbour in
    //      lockstep (that caused a bright clump that jumped back and forth);
    //  (2) m_count is updated incrementally as particles move, so later
    //      particles see the density their neighbours just created.
    const int target = 2;
    std::fill(m_count.begin(), m_count.end(), 0);
    for (std::size_t idx = 0; idx < m_particles.size(); ++idx) {
        const Particle3D& pt = m_particles[idx];
        int i = static_cast<int>(std::floor(pt.x));
        int j = static_cast<int>(std::floor(pt.y));
        int k = static_cast<int>(std::floor(pt.z));
        i = std::max(0, std::min(m_n - 1, i));
        j = std::max(0, std::min(m_n - 1, j));
        k = std::max(0, std::min(m_n - 1, k));
        ++m_count[pIdx(i, j, k)];
    }

    const float maxShift = 0.32f;
    for (std::size_t idx = 0; idx < m_particles.size(); ++idx) {
        Particle3D& pt = m_particles[idx];
        int i = static_cast<int>(std::floor(pt.x));
        int j = static_cast<int>(std::floor(pt.y));
        int k = static_cast<int>(std::floor(pt.z));
        i = std::max(0, std::min(m_n - 1, i));
        j = std::max(0, std::min(m_n - 1, j));
        k = std::max(0, std::min(m_n - 1, k));
        const int here = pIdx(i, j, k);
        const int excess = m_count[here] - target;
        if (excess <= 0) continue;

        // Pick the least crowded neighbour, with a random tie-break so a
        // clump disperses in many directions instead of one coherent jump.
        int bestI = -1, bestJ = -1, bestK = -1;
        float bestScore = 1e9f;
        for (int dk = -1; dk <= 1; ++dk) {
            for (int dj = -1; dj <= 1; ++dj) {
                for (int di = -1; di <= 1; ++di) {
                    if (di == 0 && dj == 0 && dk == 0) continue;
                    const int ni = i + di, nj = j + dj, nk = k + dk;
                    if (ni < 0 || ni >= m_n || nj < 0 || nj >= m_n || nk < 0 || nk >= m_n) continue;
                    const float score = static_cast<float>(m_count[pIdx(ni, nj, nk)])
                                      + relaxJitter(idx, ni, nj, nk) * 1.6f;
                    if (score < bestScore) {
                        bestScore = score;
                        bestI = ni; bestJ = nj; bestK = nk;
                    }
                }
            }
        }
        if (bestI < 0) continue;

        const int dest = pIdx(bestI, bestJ, bestK);
        if (dest != here) {
            --m_count[here];
            ++m_count[dest];
        }

        const float dx = static_cast<float>(bestI - i);
        const float dy = static_cast<float>(bestJ - j);
        const float dz = static_cast<float>(bestK - k);
        const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (len < 1e-6f) continue;
        const float shift = std::min(maxShift, 0.09f * static_cast<float>(excess));
        pt.x += (dx / len) * shift;
        pt.y += (dy / len) * shift;
        pt.z += (dz / len) * shift;
        constrainToBox(pt);
    }
}

void FlipSolver3D::advect(float dt) {
    const float maxSpeed = 8.0f;
    for (Particle3D& pt : m_particles) {
        pt.vx *= 0.99f; pt.vy *= 0.99f; pt.vz *= 0.99f;
        const float speed = std::sqrt(pt.vx * pt.vx + pt.vy * pt.vy + pt.vz * pt.vz);
        if (speed > maxSpeed) {
            const float s = maxSpeed / speed;
            pt.vx *= s; pt.vy *= s; pt.vz *= s;
        }
        pt.x += pt.vx * dt;
        pt.y += pt.vy * dt;
        pt.z += pt.vz * dt;
        constrainToBox(pt);
    }
}

void FlipSolver3D::step(float gx, float gy, float gz, float dt) {
    clearGrid();
    markFluidCells();
    particlesToGrid();
    applyForces(gx, gy, gz, dt);
    project(28);
    gridToParticles(m_flipRatio);
    advect(dt);
    for (int k = 0; k < 2; ++k) relaxParticles();
}

void FlipSolver3D::writeParticles(float* out) const {
    for (std::size_t idx = 0; idx < m_particles.size(); ++idx) {
        const Particle3D& pt = m_particles[idx];
        out[idx * 4 + 0] = pt.x;
        out[idx * 4 + 1] = pt.y;
        out[idx * 4 + 2] = pt.z;
        out[idx * 4 + 3] = std::sqrt(pt.vx * pt.vx + pt.vy * pt.vy + pt.vz * pt.vz);
    }
}
