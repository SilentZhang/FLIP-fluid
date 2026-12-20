#ifndef FLIPFLUID_FLIP_SOLVER_3D_H
#define FLIPFLUID_FLIP_SOLVER_3D_H

#include <vector>
#include <cstddef>

// A true 3D FLIP (Fluid Implicit Particle) solver in a cubic container.
// Completely independent of the 2D FlipSolver: the 2D solver (rectangle +
// heart) is left untouched. Only the 3D view uses this class.
//
// - Uniform 3D MAC staggered grid: u/v/w velocities on cell faces.
// - Trilinear P2G / G2P transfer with a PIC/FLIP blend.
// - Free-surface pressure projection (SOR) with the six box walls as solid.
// - Gravity is a full 3-axis vector (gx, gy, gz).
struct Particle3D {
    float x, y, z;      // position in grid units, [0, n]
    float vx, vy, vz;   // velocity in grid units / frame
};

class FlipSolver3D {
public:
    FlipSolver3D(int n, int particleCount);
    ~FlipSolver3D();

    // gx, gy, gz: acceleration in grid-units per frame^2 (already scaled by caller).
    // dt: frame scale (normally 1.0).
    void step(float gx, float gy, float gz, float dt);
    void reset();

    int particleCount() const { return static_cast<int>(m_particles.size()); }
    int gridSize() const { return m_n; }

    // Writes 4 floats per particle: x, y, z, speed (velocity magnitude).
    void writeParticles(float* out) const;

private:
    int m_n;
    float m_h;
    float m_flipRatio;

    std::vector<Particle3D> m_particles;

    // MAC staggered grid.
    std::vector<float> m_u;       // (n+1) * n * n : x velocity at x-faces
    std::vector<float> m_v;       // n * (n+1) * n : y velocity at y-faces
    std::vector<float> m_w;       // n * n * (n+1) : z velocity at z-faces
    std::vector<float> m_uPrev;   // grid velocity right after P2G (FLIP delta)
    std::vector<float> m_vPrev;
    std::vector<float> m_wPrev;
    std::vector<float> m_uw;      // accumulated interpolation weights
    std::vector<float> m_vw;
    std::vector<float> m_ww;
    std::vector<float> m_p;       // pressure at cell centres : n^3
    std::vector<float> m_div;     // divergence at cell centres : n^3
    std::vector<unsigned char> m_fluid; // 1 where a cell contains fluid : n^3
    std::vector<int> m_count;     // particles per cell, for density relaxation : n^3

    // Linear index helpers. i is the velocity axis; j/k are the other two.
    int uIdx(int i, int j, int k) const { return (k * m_n + j) * (m_n + 1) + i; }
    int vIdx(int i, int j, int k) const { return (k * (m_n + 1) + j) * m_n + i; }
    int wIdx(int i, int j, int k) const { return (k * m_n + j) * m_n + i; }
    int pIdx(int i, int j, int k) const { return (k * m_n + j) * m_n + i; }

    void clearGrid();
    void markFluidCells();
    void particlesToGrid();
    void applyForces(float gx, float gy, float gz, float dt);
    void project(int iterations);
    void gridToParticles(float flipRatio);
    void advect(float dt);
    void relaxParticles();
    void constrainToBox(Particle3D& pt) const;
};

#endif // FLIPFLUID_FLIP_SOLVER_3D_H
