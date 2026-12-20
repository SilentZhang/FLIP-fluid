#ifndef FLIPFLUID_FLIP_SOLVER_H
#define FLIPFLUID_FLIP_SOLVER_H

#include <vector>
#include <cstddef>

// A 2D FLIP (Fluid Implicit Particle) solver.
// - MAC staggered grid holds velocity and pressure.
// - Particles carry velocity; velocity is transferred grid<->particles
//   with a PIC/FLIP blend each frame.
struct Particle {
    float x;
    float y;
    float vx;
    float vy;
    float hx;     // home position (heart mode): anchor for the gentle spring
    float hy;
    float phase;  // per-particle animation phase for calm drifting
};

class FlipSolver {
public:
    FlipSolver(int nx, int ny, int particleCount);
    ~FlipSolver();

    // gx, gy: acceleration in grid-units per frame^2 (already scaled by caller)
    // dt: frame scale (normally 1.0)
    void step(float gx, float gy, float dt);

    void reset();

    // 0 = rectangular container, 1 = heart-shaped container, 2 = hourglass.
    void setShape(int shape) {
        if (shape < 0 || shape > 2) return;
        m_shape = shape;
        const int total = static_cast<int>(m_particles.size());
        // Heart and hourglass render only a subset so individual grains are
        // visible and the flow reads clearly. Keep these counts in sync with
        // FluidRenderer.HEART_PARTICLES / SAND_PARTICLES.
        int wanted = total;
        if (shape == 1) wanted = 1800;
        else if (shape == 2) wanted = 1400;
        m_activeCount = total < wanted ? total : wanted;
        reset();
    }
    int shape() const { return m_shape; }

    // Screen aspect ratio (width / height). The renderer stretches the nx x ny
    // grid over the whole viewport, so on a portrait screen a world-square
    // heart would appear vertically stretched. The solver uses this to scale
    // the heart's Y extent so it keeps a natural shape on screen.
    void setAspect(float aspect) { m_aspect = aspect; }

    int particleCount() const { return static_cast<int>(m_particles.size()); }

    // Writes 3 floats per particle: x, y, speed.
    void writeParticles(float* out) const;

private:
    int m_nx;
    int m_ny;
    float m_h;
    float m_flipRatio;
    int m_shape;              // 0 = rectangle, 1 = heart, 2 = hourglass
    int m_activeCount;        // particles participating in physics
    float m_aspect;           // screen width / height, for heart aspect compensation
    float m_heartTime;        // animation clock for the calm heart drift

    std::vector<Particle> m_particles;

    std::vector<float> m_u;       // (nx+1) * ny  : x velocity at vertical faces
    std::vector<float> m_v;       // nx * (ny+1)  : y velocity at horizontal faces
    std::vector<float> m_uPrev;   // grid velocity right after P2G (for FLIP delta)
    std::vector<float> m_vPrev;
    std::vector<float> m_uw;      // accumulated interpolation weights
    std::vector<float> m_vw;
    std::vector<float> m_p;       // pressure at cell centres : nx * ny
    std::vector<float> m_div;     // divergence at cell centres : nx * ny
    std::vector<unsigned char> m_fluid; // 1 where a cell contains fluid : nx * ny
    std::vector<unsigned char> m_solid; // 1 where a cell is OUTSIDE the container (wall) : nx * ny
    std::vector<int> m_count;     // particles per cell, for density relaxation : nx * ny

    int uIdx(int i, int j) const { return j * (m_nx + 1) + i; }
    int vIdx(int i, int j) const { return j * m_nx + i; }
    int pIdx(int i, int j) const { return j * m_nx + i; }

    void clearGrid();
    void markFluidCells();
    void particlesToGrid();
    void applyForces(float gx, float gy, float dt);
    void project(int iterations);
    void gridToParticles(float flipRatio);
    void advect(float dt);
    void relaxParticles();

    // Half-width of the hourglass at a world-space Y (grid cells). Two
    // funnels meet at a narrow neck so gravity drives sand through the gap.
    float hourglassHalfWidth(float y) const;

    // Signed value of the heart implicit curve at a world-space point.
    // Negative inside, positive outside. Units are grid cells.
    float heartField(float x, float y) const;
    // World-space gradient of the heart field (outward direction).
    void heartGradient(float x, float y, float& gx, float& gy) const;
    // True if a point lies inside the active container.
    bool insideDomain(float x, float y) const;
    // Push a particle back inside the active container and reflect velocity.
    void constrainToDomain(Particle& pt) const;
};

#endif // FLIPFLUID_FLIP_SOLVER_H
