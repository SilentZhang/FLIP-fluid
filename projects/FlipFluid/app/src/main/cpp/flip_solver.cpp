#include "flip_solver.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace {

float rand01() {
    return static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX);
}

// Heart curve is defined in a normalised space where the implicit equation
// (x^2 + y^2 - 1)^3 - x^2 y^3 <= 0 holds inside. The classic heart has roughly
// y in [-1.3, 1.0] and x in [-1.15, 1.15] (near-square).
//
// The renderer maps the nx x ny grid straight onto the whole viewport, so one
// world-X unit spans W/nx screen pixels while one world-Y unit spans H/ny.
// On a portrait screen that turns a world-square heart into a tall stripe.
// We therefore scale world Y by aspect (W/H) relative to X so that one world
// unit is the same pixel length on both axes and the heart looks natural.
void heartScales(int nx, int ny, float aspect, float& scaleX, float& scaleY) {
    scaleX = static_cast<float>(nx) * 0.40f;                 // ~1.15 half-width
    scaleY = scaleX * aspect * (static_cast<float>(ny) / static_cast<float>(nx));
}

void heartToNorm(float wx, float wy, int nx, int ny, float aspect, float& x, float& y) {
    const float cx = static_cast<float>(nx) * 0.5f;
    const float cy = static_cast<float>(ny) * 0.5f + 1.0f; // slight upward bias
    float scaleX, scaleY;
    heartScales(nx, ny, aspect, scaleX, scaleY);
    x = (wx - cx) / scaleX;
    y = (wy - cy) / scaleY; // grid Y grows up; classic heart lobes at +y
}

// Hourglass geometry, in grid cells. The neck is deliberately ~4 cells wide
// so a stream of grains can pass through it instead of jamming; everything
// above and below flares out into a funnel. FluidRenderer duplicates these
// numbers when it draws the glass outline — keep the two in sync.
constexpr float kNeckHalfWidth = 1.9f;
constexpr float kNeckHalfHeight = 1.6f;
constexpr float kGlassMarginY = 10.0f;
constexpr float kGlassWidthRatio = 0.36f;

} // namespace

FlipSolver::FlipSolver(int nx, int ny, int particleCount)
    : m_nx(nx),
      m_ny(ny),
      m_h(1.0f),
      m_flipRatio(0.82f),
      m_shape(0),
      m_activeCount(particleCount),
      m_aspect(0.5f), // sensible portrait default; overwritten by onSurfaceChanged
      m_heartTime(0.0f),
      m_particles(static_cast<std::size_t>(particleCount)),
      m_u(static_cast<std::size_t>((nx + 1) * ny), 0.0f),
      m_v(static_cast<std::size_t>(nx * (ny + 1)), 0.0f),
      m_uPrev(static_cast<std::size_t>((nx + 1) * ny), 0.0f),
      m_vPrev(static_cast<std::size_t>(nx * (ny + 1)), 0.0f),
      m_uw(static_cast<std::size_t>((nx + 1) * ny), 0.0f),
      m_vw(static_cast<std::size_t>(nx * (ny + 1)), 0.0f),
      m_p(static_cast<std::size_t>(nx * ny), 0.0f),
      m_div(static_cast<std::size_t>(nx * ny), 0.0f),
      m_fluid(static_cast<std::size_t>(nx * ny), 0),
      m_solid(static_cast<std::size_t>(nx * ny), 0),
      m_count(static_cast<std::size_t>(nx * ny), 0) {
    reset();
}

FlipSolver::~FlipSolver() = default;

float FlipSolver::hourglassHalfWidth(float y) const {
    const float neckY = static_cast<float>(m_ny) * 0.5f;
    const float ay = std::fabs(y - neckY);
    if (ay <= kNeckHalfHeight) return kNeckHalfWidth;
    const float span = static_cast<float>(m_ny) * 0.5f
                       - kGlassMarginY - kNeckHalfHeight;
    float t = (ay - kNeckHalfHeight) / (span > 0.1f ? span : 1.0f);
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    const float maxHalfWidth = static_cast<float>(m_nx) * kGlassWidthRatio;
    // Classic hourglass bulb: swells smoothly out of the neck, reaches its
    // widest point about 70% up, then tapers slightly into the flat rim where
    // the wooden frame clamps it. Much rounder than a straight cone.
    float flare;
    if (t < 0.7f) {
        const float u = t / 0.7f;
        flare = std::sin(u * 1.5707963f);          // 0 -> 1, round swell
    } else {
        const float u = (t - 0.7f) / 0.3f;
        flare = 1.0f - 0.22f * u * u;              // 1 -> 0.78, rim tapers in
    }
    return kNeckHalfWidth + (maxHalfWidth - kNeckHalfWidth) * flare;
}

float FlipSolver::heartField(float wx, float wy) const {
    float x, y;
    heartToNorm(wx, wy, m_nx, m_ny, m_aspect, x, y);
    const float r2 = x * x + y * y - 1.0f;
    return r2 * r2 * r2 - x * x * y * y * y;
}

void FlipSolver::heartGradient(float wx, float wy, float& gx, float& gy) const {
    // Analytic gradient of f = (x^2+y^2-1)^3 - x^2 y^3 in normalised space,
    // then chain-rule by 1/scale into world (grid) space.
    float x, y;
    heartToNorm(wx, wy, m_nx, m_ny, m_aspect, x, y);
    const float r2 = x * x + y * y - 1.0f;
    const float dfx = 6.0f * x * r2 * r2 - 2.0f * x * y * y * y;
    const float dfy = 6.0f * y * r2 * r2 - 3.0f * x * x * y * y;
    float scaleX, scaleY;
    heartScales(m_nx, m_ny, m_aspect, scaleX, scaleY);
    gx = dfx / scaleX;
    gy = dfy / scaleY;
}

bool FlipSolver::insideDomain(float wx, float wy) const {
    if (m_shape == 1) {
        return heartField(wx, wy) <= 0.0f;
    }
    if (m_shape == 2) {
        const float yMin = kGlassMarginY;
        const float yMax = static_cast<float>(m_ny) - kGlassMarginY;
        if (wy < yMin || wy > yMax) return false;
        const float cx = static_cast<float>(m_nx) * 0.5f;
        return std::fabs(wx - cx) <= hourglassHalfWidth(wy);
    }
    return wx >= 0.5f && wx <= static_cast<float>(m_nx) - 0.5f &&
           wy >= 0.5f && wy <= static_cast<float>(m_ny) - 0.5f;
}

void FlipSolver::constrainToDomain(Particle& pt) const {
    if (m_shape == 0) {
        const float radius = 0.5f;
        if (pt.x < radius) { pt.x = radius; pt.vx = 0.0f; }
        else if (pt.x > static_cast<float>(m_nx) - radius) {
            pt.x = static_cast<float>(m_nx) - radius; pt.vx = 0.0f;
        }
        if (pt.y < radius) { pt.y = radius; pt.vy = 0.0f; }
        else if (pt.y > static_cast<float>(m_ny) - radius) {
            pt.y = static_cast<float>(m_ny) - radius; pt.vy = 0.0f;
        }
        return;
    }

    if (m_shape == 2) {
        const float radius = 0.45f;
        const float yMin = kGlassMarginY + radius;
        const float yMax = static_cast<float>(m_ny) - kGlassMarginY - radius;
        bool clampedY = false;
        if (pt.y < yMin) { pt.y = yMin; clampedY = true; }
        else if (pt.y > yMax) { pt.y = yMax; clampedY = true; }

        const float cx = static_cast<float>(m_nx) * 0.5f;
        const float hw = std::max(0.2f, hourglassHalfWidth(pt.y) - radius);
        bool clampedX = false;
        if (pt.x < cx - hw) { pt.x = cx - hw; clampedX = true; }
        else if (pt.x > cx + hw) { pt.x = cx + hw; clampedX = true; }

        if (clampedY) pt.vy = 0.0f;
        if (clampedX) {
            // Project away the outward component against the sloping glass so
            // grains slide down the funnel toward the neck instead of sticking.
            const float d = 0.1f;
            const float slope = (hourglassHalfWidth(pt.y + d)
                                 - hourglassHalfWidth(pt.y - d)) / (2.0f * d);
            const float side = (pt.x >= cx) ? 1.0f : -1.0f;
            float ox = side, oy = -slope;
            const float len = std::sqrt(ox * ox + oy * oy);
            if (len > 1e-6f) {
                ox /= len; oy /= len;
                const float vn = pt.vx * ox + pt.vy * oy;
                if (vn > 0.0f) { pt.vx -= ox * vn; pt.vy -= oy * vn; }
            }
        }
        return;
    }

    // Heart: walk the particle back toward the f=0 isocontour using a bounded
    // gradient-descent step. Newton steps (f/|grad|^2) explode near the cusp
    // where the gradient vanishes, so we use a fixed small step instead.
    for (int iter = 0; iter < 30; ++iter) {
        const float f = heartField(pt.x, pt.y);
        if (f <= 0.0f) break;
        float gx, gy;
        heartGradient(pt.x, pt.y, gx, gy);
        const float glen = std::sqrt(gx * gx + gy * gy);
        if (glen < 1e-6f) break;
        // Descend along -grad by a small fixed world-space distance.
        pt.x -= (gx / glen) * 0.5f;
        pt.y -= (gy / glen) * 0.5f;
    }
    // Remove the outward velocity component so particles slide along the wall.
    float gx, gy;
    heartGradient(pt.x, pt.y, gx, gy);
    const float glen = std::sqrt(gx * gx + gy * gy);
    if (glen > 1e-6f) {
        gx /= glen;
        gy /= glen;
        const float vn = pt.vx * gx + pt.vy * gy;
        if (vn > 0.0f) {
            pt.vx -= gx * vn;
            pt.vy -= gy * vn;
        }
    }
}

void FlipSolver::reset() {
    if (m_shape == 1) {
        // Real liquid: seed a pool in the lower half of the heart. Gravity and
        // the FLIP pressure solve then settle it into a level free surface that
        // tilts with the phone, leaving the upper lobes visibly empty.
        // Mirror sampling keeps the initial pool left/right symmetric.
        const float cx = static_cast<float>(m_nx) * 0.5f;
        const float cy = static_cast<float>(m_ny) * 0.5f + 1.0f;
        float scaleX, scaleY;
        heartScales(m_nx, m_ny, m_aspect, scaleX, scaleY);
        const float spanX = scaleX * 1.3f; // heart x reaches ~1.15 in normalised space
        const float yLow = cy - scaleY * 1.25f; // near the bottom cusp
        const float yHigh = cy + scaleY * 0.15f;// a shallow pool in the lower half
        std::size_t index = 0;
        auto place = [&](float px, float py) {
            Particle& p = m_particles[index++];
            p.x = px; p.y = py;
            p.vx = 0.0f; p.vy = 0.0f;
            p.hx = px; p.hy = py;
            p.phase = rand01() * 6.2831853f;
        };
        int guard = 0;
        while (index + 1 < static_cast<std::size_t>(m_activeCount) && guard < 400000) {
            ++guard;
            const float dx = (rand01() * 2.0f - 1.0f) * spanX;
            const float y = yLow + rand01() * (yHigh - yLow);
            if (!insideDomain(cx + dx, y)) continue;
            place(cx + dx, y);
            place(cx - dx, y);
        }
        // Fallback for any leftover slot: bottom centre of the heart.
        while (index < static_cast<std::size_t>(m_activeCount)) {
            place(cx, yLow + 0.5f);
        }
        // Inactive particles (heart renders only the first HEART_PARTICLES)
        // are parked outside the domain so they can never influence anything.
        for (std::size_t i = static_cast<std::size_t>(m_activeCount); i < m_particles.size(); ++i) {
            Particle& p = m_particles[i];
            p.x = -100.0f; p.y = -100.0f;
            p.vx = 0.0f; p.vy = 0.0f;
            p.hx = p.x; p.hy = p.y;
            p.phase = 0.0f;
        }
    } else if (m_shape == 2) {
        // Sand starts packed in the upper bulb. The normal FLIP pipeline then
        // drains it through the neck; flipping the phone reverses gravity and
        // the flow reverses with it, exactly like a real hourglass.
        const float cx = static_cast<float>(m_nx) * 0.5f;
        const float neckY = static_cast<float>(m_ny) * 0.5f;
        const float yLow = neckY + 0.6f;
        const float yHigh = static_cast<float>(m_ny) - kGlassMarginY - 1.0f;
        const float maxHalf = static_cast<float>(m_nx) * kGlassWidthRatio;
        std::size_t index = 0;
        auto place = [&](float px, float py) {
            Particle& p = m_particles[index++];
            p.x = px; p.y = py;
            p.vx = 0.0f; p.vy = 0.0f;
            p.hx = px; p.hy = py;
            p.phase = rand01() * 6.2831853f;
        };
        int guard = 0;
        while (index + 1 < static_cast<std::size_t>(m_activeCount) && guard < 400000) {
            ++guard;
            const float dx = (rand01() * 2.0f - 1.0f) * maxHalf;
            const float y = yLow + rand01() * (yHigh - yLow);
            if (!insideDomain(cx + dx, y)) continue;
            place(cx + dx, y);
            place(cx - dx, y);
        }
        while (index < static_cast<std::size_t>(m_activeCount)) {
            place(cx, yLow + 0.5f);
        }
        for (std::size_t i = static_cast<std::size_t>(m_activeCount); i < m_particles.size(); ++i) {
            Particle& p = m_particles[i];
            p.x = -100.0f; p.y = -100.0f;
            p.vx = 0.0f; p.vy = 0.0f;
            p.hx = p.x; p.hy = p.y;
            p.phase = 0.0f;
        }
    } else {
        // Dam-break style initial block in the lower-left area.
        const float spacing = 0.72f;
        const float left = 2.0f;
        const float right = m_nx * 0.80f;
        const float bottom = 2.0f;
        const float top = m_ny * 0.55f;

        std::size_t index = 0;
        for (float y = bottom; y < top; y += spacing) {
            for (float x = left; x < right; x += spacing) {
                if (index >= m_particles.size()) break;
                Particle& p = m_particles[index++];
                p.x = x + rand01() * 0.16f;
                p.y = y + rand01() * 0.16f;
                p.vx = 0.0f;
                p.vy = 0.0f;
                p.hx = p.x; p.hy = p.y;
                p.phase = rand01() * 6.2831853f;
            }
        }
        while (index < m_particles.size()) {
            Particle& p = m_particles[index++];
            p.x = left + rand01() * (right - left);
            p.y = bottom + rand01() * (top - bottom);
            p.vx = 0.0f;
            p.vy = 0.0f;
            p.hx = p.x; p.hy = p.y;
            p.phase = rand01() * 6.2831853f;
        }
    }
    clearGrid();
    std::fill(m_p.begin(), m_p.end(), 0.0f);
    std::fill(m_div.begin(), m_div.end(), 0.0f);
}

void FlipSolver::clearGrid() {
    std::fill(m_u.begin(), m_u.end(), 0.0f);
    std::fill(m_v.begin(), m_v.end(), 0.0f);
    std::fill(m_uw.begin(), m_uw.end(), 0.0f);
    std::fill(m_vw.begin(), m_vw.end(), 0.0f);
    // m_p is intentionally kept across frames as a warm start for the
    // pressure solve; air cells are zeroed in project().
    std::fill(m_div.begin(), m_div.end(), 0.0f);
}

void FlipSolver::markFluidCells() {
    std::fill(m_fluid.begin(), m_fluid.end(), 0);
    std::fill(m_solid.begin(), m_solid.end(), 0);
    // Heart / hourglass: every cell whose centre lies OUTSIDE the container
    // is a solid wall, not air. This distinction is essential — treating a
    // sloped wall as a free surface (p=0) lets the liquid leak through it.
    // Solid walls use Neumann pressure so they hold a hydrostatic column.
    if (m_shape != 0) {
        for (int j = 0; j < m_ny; ++j) {
            for (int i = 0; i < m_nx; ++i) {
                if (!insideDomain(static_cast<float>(i) + 0.5f,
                                  static_cast<float>(j) + 0.5f)) {
                    m_solid[pIdx(i, j)] = 1;
                }
            }
        }
    }
    for (int idx = 0; idx < m_activeCount; ++idx) {
        const Particle& pt = m_particles[idx];
        int i = static_cast<int>(std::floor(pt.x));
        int j = static_cast<int>(std::floor(pt.y));
        i = std::max(0, std::min(m_nx - 1, i));
        j = std::max(0, std::min(m_ny - 1, j));
        m_fluid[pIdx(i, j)] = 1;
    }
    // One dilation pass closes holes between sparsely populated cells so the
    // pressure region stays connected and can support a hydrostatic column.
    // Volume growth under shaking is handled separately by relaxParticles(),
    // which keeps particle density bounded instead of inflating indefinitely.
    std::vector<unsigned char> dilated = m_fluid;
    for (int j = 0; j < m_ny; ++j) {
        for (int i = 0; i < m_nx; ++i) {
            if (!m_fluid[pIdx(i, j)]) continue;
            const int nbs[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
            for (const auto& nb : nbs) {
                const int ni = i + nb[0], nj = j + nb[1];
                if (ni < 0 || ni >= m_nx || nj < 0 || nj >= m_ny) continue;
                // The pressure domain must not spill past a sloped wall:
                // cells whose centre is outside the container stay air (p=0),
                // so the liquid is backed by the wall instead of leaking
                // through it and jittering against constrainToDomain.
                if (m_shape != 0 &&
                    !insideDomain(static_cast<float>(ni) + 0.5f,
                                  static_cast<float>(nj) + 0.5f)) continue;
                dilated[pIdx(ni, nj)] = 1;
            }
        }
    }
    m_fluid.swap(dilated);
}

void FlipSolver::particlesToGrid() {
    for (int idx = 0; idx < m_activeCount; ++idx) {
        const Particle& pt = m_particles[idx];
        const float px = pt.x;
        const float py = pt.y;

        // u-faces live at (i, j + 0.5)
        int i0 = static_cast<int>(std::floor(px));
        int j0 = static_cast<int>(std::floor(py - 0.5f));
        float fx = px - static_cast<float>(i0);
        float fy = (py - 0.5f) - static_cast<float>(j0);
        float w[4] = {
            (1.0f - fx) * (1.0f - fy),
            fx * (1.0f - fy),
            (1.0f - fx) * fy,
            fx * fy
        };
        int ii[4] = {i0, i0 + 1, i0, i0 + 1};
        int jj[4] = {j0, j0, j0 + 1, j0 + 1};
        for (int k = 0; k < 4; ++k) {
            if (ii[k] >= 0 && ii[k] <= m_nx && jj[k] >= 0 && jj[k] < m_ny) {
                const int id = uIdx(ii[k], jj[k]);
                m_u[id] += pt.vx * w[k];
                m_uw[id] += w[k];
            }
        }

        // v-faces live at (i + 0.5, j)
        i0 = static_cast<int>(std::floor(px - 0.5f));
        j0 = static_cast<int>(std::floor(py));
        fx = (px - 0.5f) - static_cast<float>(i0);
        fy = py - static_cast<float>(j0);
        w[0] = (1.0f - fx) * (1.0f - fy);
        w[1] = fx * (1.0f - fy);
        w[2] = (1.0f - fx) * fy;
        w[3] = fx * fy;
        ii[0] = i0; ii[1] = i0 + 1; ii[2] = i0;     ii[3] = i0 + 1;
        jj[0] = j0; jj[1] = j0;     jj[2] = j0 + 1; jj[3] = j0 + 1;
        for (int k = 0; k < 4; ++k) {
            if (ii[k] >= 0 && ii[k] < m_nx && jj[k] >= 0 && jj[k] <= m_ny) {
                const int id = vIdx(ii[k], jj[k]);
                m_v[id] += pt.vy * w[k];
                m_vw[id] += w[k];
            }
        }
    }

    for (std::size_t i = 0; i < m_u.size(); ++i) {
        if (m_uw[i] > 1e-6f) m_u[i] /= m_uw[i];
    }
    for (std::size_t i = 0; i < m_v.size(); ++i) {
        if (m_vw[i] > 1e-6f) m_v[i] /= m_vw[i];
    }

    // Snapshot for the FLIP delta (velocity before forces/projection).
    m_uPrev = m_u;
    m_vPrev = m_v;
}

void FlipSolver::applyForces(float gx, float gy, float dt) {
    // Gravity acts only on faces adjacent to fluid. Air faces stay at rest;
    // this is what lets a free surface form instead of a full-box pressure field.
    for (int j = 0; j < m_ny; ++j) {
        for (int i = 1; i < m_nx; ++i) {
            const bool fluidLeft = m_fluid[pIdx(i - 1, j)] != 0;
            const bool fluidRight = m_fluid[pIdx(i, j)] != 0;
            if (fluidLeft || fluidRight) {
                m_u[uIdx(i, j)] += gx * dt;
            }
        }
    }
    for (int j = 1; j < m_ny; ++j) {
        for (int i = 0; i < m_nx; ++i) {
            const bool fluidBelow = m_fluid[pIdx(i, j - 1)] != 0;
            const bool fluidAbove = m_fluid[pIdx(i, j)] != 0;
            if (fluidBelow || fluidAbove) {
                m_v[vIdx(i, j)] += gy * dt;
            }
        }
    }
}

void FlipSolver::project(int iterations) {
    const bool wallShape = (m_shape != 0);
    // Solid walls: no normal flow through the boundary. For the heart and
    // hourglass the wall is the set of solid cells; for the rectangle it is
    // the grid border (solid mask stays empty there).
    for (int j = 0; j < m_ny; ++j) {
        for (int i = 0; i <= m_nx; ++i) {
            if (i == 0 || i == m_nx ||
                (wallShape && ((i > 0 && m_solid[pIdx(i - 1, j)]) ||
                               (i < m_nx && m_solid[pIdx(i, j)])))) {
                m_u[uIdx(i, j)] = 0.0f;
            }
        }
    }
    for (int i = 0; i < m_nx; ++i) {
        for (int j = 0; j <= m_ny; ++j) {
            if (j == 0 || j == m_ny ||
                (wallShape && ((j > 0 && m_solid[pIdx(i, j - 1)]) ||
                               (j < m_ny && m_solid[pIdx(i, j)])))) {
                m_v[vIdx(i, j)] = 0.0f;
            }
        }
    }

    // Divergence of the MAC grid, computed only where fluid exists.
    for (int j = 0; j < m_ny; ++j) {
        for (int i = 0; i < m_nx; ++i) {
            const int c = pIdx(i, j);
            if (!m_fluid[c]) { m_div[c] = 0.0f; continue; }
            m_div[c] =
                (m_u[uIdx(i + 1, j)] - m_u[uIdx(i, j)] +
                 m_v[vIdx(i, j + 1)] - m_v[vIdx(i, j)]) / m_h;
        }
    }

    // Pressure solve:
    //  - fluid cells: solved (SOR);
    //  - air cells (inside container, no fluid): p = 0 -> free surface;
    //  - solid cells (outside container wall): mirrored Neumann, neighbour
    //    pressure = own pressure, so the wall holds a hydrostatic column
    //    instead of letting the liquid drain into it.
    for (int c = 0; c < m_nx * m_ny; ++c) {
        if (!m_fluid[c]) m_p[c] = 0.0f;
    }

    auto neighbourPressure = [&](int i, int j, float self) -> float {
        if (i < 0 || i >= m_nx || j < 0 || j >= m_ny) return self; // grid border = wall
        const int c = pIdx(i, j);
        if (m_solid[c]) return self;             // Neumann wall
        if (!m_fluid[c]) return 0.0f;            // Dirichlet free surface
        return m_p[c];
    };

    const float h2 = m_h * m_h;
    const float omega = 1.7f;
    for (int k = 0; k < iterations; ++k) {
        for (int j = 0; j < m_ny; ++j) {
            for (int i = 0; i < m_nx; ++i) {
                const int c = pIdx(i, j);
                if (!m_fluid[c]) continue;
                const float self = m_p[c];
                const float pl = neighbourPressure(i - 1, j, self);
                const float pr = neighbourPressure(i + 1, j, self);
                const float pb = neighbourPressure(i, j - 1, self);
                const float pt = neighbourPressure(i, j + 1, self);
                const float target = (pl + pr + pb + pt - m_div[c] * h2) * 0.25f;
                m_p[c] = self + omega * (target - self);
            }
        }
    }

    // Subtract the pressure gradient on fluid-adjacent faces only. A wall
    // neighbour contributes the fluid side's own pressure (zero gradient),
    // an air neighbour contributes 0.
    for (int j = 0; j < m_ny; ++j) {
        for (int i = 1; i < m_nx; ++i) {
            const int cl = pIdx(i - 1, j), cr = pIdx(i, j);
            const bool fl = m_fluid[cl] != 0, fr = m_fluid[cr] != 0;
            if (!fl && !fr) continue;
            const float pL = fl ? m_p[cl] : (m_solid[cl] ? m_p[cr] : 0.0f);
            const float pR = fr ? m_p[cr] : (m_solid[cr] ? m_p[cl] : 0.0f);
            m_u[uIdx(i, j)] -= (pR - pL) / m_h;
        }
    }
    for (int j = 1; j < m_ny; ++j) {
        for (int i = 0; i < m_nx; ++i) {
            const int cb = pIdx(i, j - 1), ct = pIdx(i, j);
            const bool fb = m_fluid[cb] != 0, ft = m_fluid[ct] != 0;
            if (!fb && !ft) continue;
            const float pB = fb ? m_p[cb] : (m_solid[cb] ? m_p[ct] : 0.0f);
            const float pT = ft ? m_p[ct] : (m_solid[ct] ? m_p[cb] : 0.0f);
            m_v[vIdx(i, j)] -= (pT - pB) / m_h;
        }
    }
}

void FlipSolver::gridToParticles(float flipRatio) {
    auto sampleU = [this](const std::vector<float>& f, float px, float py) -> float {
        const int i0 = static_cast<int>(std::floor(px));
        const int j0 = static_cast<int>(std::floor(py - 0.5f));
        const float fx = px - static_cast<float>(i0);
        const float fy = (py - 0.5f) - static_cast<float>(j0);
        const int ii[4] = {i0, i0 + 1, i0, i0 + 1};
        const int jj[4] = {j0, j0, j0 + 1, j0 + 1};
        const float w[4] = {
            (1.0f - fx) * (1.0f - fy), fx * (1.0f - fy),
            (1.0f - fx) * fy,          fx * fy
        };
        float result = 0.0f;
        for (int k = 0; k < 4; ++k) {
            if (ii[k] >= 0 && ii[k] <= m_nx && jj[k] >= 0 && jj[k] < m_ny) {
                result += f[uIdx(ii[k], jj[k])] * w[k];
            }
        }
        return result;
    };

    auto sampleV = [this](const std::vector<float>& f, float px, float py) -> float {
        const int i0 = static_cast<int>(std::floor(px - 0.5f));
        const int j0 = static_cast<int>(std::floor(py));
        const float fx = (px - 0.5f) - static_cast<float>(i0);
        const float fy = py - static_cast<float>(j0);
        const int ii[4] = {i0, i0 + 1, i0, i0 + 1};
        const int jj[4] = {j0, j0, j0 + 1, j0 + 1};
        const float w[4] = {
            (1.0f - fx) * (1.0f - fy), fx * (1.0f - fy),
            (1.0f - fx) * fy,          fx * fy
        };
        float result = 0.0f;
        for (int k = 0; k < 4; ++k) {
            if (ii[k] >= 0 && ii[k] < m_nx && jj[k] >= 0 && jj[k] <= m_ny) {
                result += f[vIdx(ii[k], jj[k])] * w[k];
            }
        }
        return result;
    };

    for (int idx = 0; idx < m_activeCount; ++idx) {
        Particle& pt = m_particles[idx];
        const float oldVx = pt.vx;
        const float oldVy = pt.vy;

        const float newUx = sampleU(m_u, pt.x, pt.y);
        const float oldUx = sampleU(m_uPrev, pt.x, pt.y);
        const float newVy = sampleV(m_v, pt.x, pt.y);
        const float oldSampleVy = sampleV(m_vPrev, pt.x, pt.y);

        const float picX = newUx;
        const float picY = newVy;
        const float flipX = oldVx + (newUx - oldUx);
        const float flipY = oldVy + (newVy - oldSampleVy);

        pt.vx = (1.0f - flipRatio) * picX + flipRatio * flipX;
        pt.vy = (1.0f - flipRatio) * picY + flipRatio * flipY;
    }
}

void FlipSolver::relaxParticles() {
    // Keep particle density near a target so the fluid occupies a stable
    // volume: shaking scatters particles (they looked "more numerous" as the
    // pool spread across the screen) and settling packed them into 2 rows.
    // A position-based density relaxation pushes particles in over-full cells
    // toward the emptiest neighbour, holding ~3 particles/cell => ~2/5 screen.
    const int target = 4;
    std::fill(m_count.begin(), m_count.end(), 0);
    for (int idx = 0; idx < m_activeCount; ++idx) {
        const Particle& pt = m_particles[idx];
        int i = static_cast<int>(std::floor(pt.x));
        int j = static_cast<int>(std::floor(pt.y));
        i = std::max(0, std::min(m_nx - 1, i));
        j = std::max(0, std::min(m_ny - 1, j));
        ++m_count[pIdx(i, j)];
    }

    const float maxShift = 0.50f;
    const float neckY = static_cast<float>(m_ny) * 0.5f;
    for (int idx = 0; idx < m_activeCount; ++idx) {
        Particle& pt = m_particles[idx];
        // The hourglass neck must meter the flow. Density relaxation moves
        // positions directly, so without this guard it teleports grains past
        // the bottleneck and the bulb drains in under a second.
        if (m_shape == 2 && std::fabs(pt.y - neckY) < 9.0f) continue;
        int i = static_cast<int>(std::floor(pt.x));
        int j = static_cast<int>(std::floor(pt.y));
        i = std::max(0, std::min(m_nx - 1, i));
        j = std::max(0, std::min(m_ny - 1, j));
        const int here = pIdx(i, j);
        const int excess = m_count[here] - target;
        if (excess <= 0) continue;

        // Find the least crowded of the 8 neighbours.
        int bestI = i, bestJ = j;
        int bestCount = m_count[here];
        for (int dj = -1; dj <= 1; ++dj) {
            for (int di = -1; di <= 1; ++di) {
                if (di == 0 && dj == 0) continue;
                const int ni = i + di, nj = j + dj;
                if (ni < 0 || ni >= m_nx || nj < 0 || nj >= m_ny) continue;
                const int nc = m_count[pIdx(ni, nj)];
                if (nc < bestCount) {
                    bestCount = nc;
                    bestI = ni;
                    bestJ = nj;
                }
            }
        }
        if (bestI == i && bestJ == j) continue;

        const float dirX = static_cast<float>(bestI - i);
        const float dirY = static_cast<float>(bestJ - j);
        const float len = std::sqrt(dirX * dirX + dirY * dirY);
        const float shift = std::min(maxShift, 0.12f * static_cast<float>(excess));
        const float newX = pt.x + (dirX / len) * shift;
        const float newY = pt.y + (dirY / len) * shift;
        // Only accept the relaxation move if it stays inside the container.
        if (insideDomain(newX, newY)) {
            pt.x = newX;
            pt.y = newY;
        }
    }
}

void FlipSolver::advect(float dt) {
    const float neckY = static_cast<float>(m_ny) * 0.5f;
    for (int idx = 0; idx < m_activeCount; ++idx) {
        Particle& pt = m_particles[idx];
        // The hourglass neck meters the flow: grains slow down while crossing
        // it so the upper bulb drains over seconds, then fall freely into the
        // lower bulb — the behaviour that makes an hourglass read as one.
        float damping = 0.99f;
        float maxSpeed = 6.0f;
        if (m_shape == 2 && std::fabs(pt.y - neckY) < 9.0f) {
            damping = 0.65f;
            maxSpeed = 0.3f;
        }
        pt.vx *= damping;
        pt.vy *= damping;

        const float speed = std::sqrt(pt.vx * pt.vx + pt.vy * pt.vy);
        if (speed > maxSpeed) {
            const float s = maxSpeed / speed;
            pt.vx *= s;
            pt.vy *= s;
        }

        pt.x += pt.vx * dt;
        pt.y += pt.vy * dt;

        constrainToDomain(pt);
    }
}

void FlipSolver::step(float gx, float gy, float dt) {
    // All three shapes run the same FLIP pipeline so gravity produces a real,
    // tiltable free surface. The container geometry is enforced solely by
    // insideDomain()/constrainToDomain() (box, heart curve, hourglass funnels).
    clearGrid();
    markFluidCells();
    particlesToGrid();
    applyForces(gx, gy, dt);
    project(60);
    gridToParticles(m_flipRatio);
    advect(dt);
    for (int k = 0; k < 3; ++k) relaxParticles();
}

void FlipSolver::writeParticles(float* out) const {
    for (std::size_t i = 0; i < m_particles.size(); ++i) {
        const Particle& p = m_particles[i];
        out[i * 3]     = p.x;
        out[i * 3 + 1] = p.y;
        out[i * 3 + 2] = std::sqrt(p.vx * p.vx + p.vy * p.vy);
    }
}
