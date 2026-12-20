package com.appdev.flipfluid;

import android.opengl.GLES20;
import android.opengl.GLSurfaceView;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

/**
 * OpenGL ES 2.0 renderer that steps the FLIP solver and draws its particles.
 * Supports two views: 0 = flat 2D rectangle, 1 = pseudo-3D cube. In 3D the
 * physics solver stays 2D; particles are spread across a fixed depth layer
 * and rendered through a perspective camera that can be orbited by dragging.
 */
public class FluidRenderer implements GLSurfaceView.Renderer {

    public static final int GRID_X = 48;
    public static final int GRID_Y = 72;
    // True-3D solver grid. 16^3 keeps particle density high enough (~2/cell
    // in the lower half) for a readable liquid body, and runs cheaply.
    public static final int GRID_3D = 16;
    public static final int PARTICLES = 4200;
    // Heart mode renders only a subset so individual gems are visible and the
    // flow reads clearly; blue rectangle keeps the full dense fluid.
    // Real liquid surface: enough particles to fill the lower half of the heart
    // so a visible free surface forms instead of a tiny puddle at the cusp.
    private static final int HEART_PARTICLES = 1800;
    // Hourglass uses a smaller subset: the upper bulb fills densely while a
    // thin stream drains through the neck, so the falling sand stays readable.
    // Keep in sync with FlipSolver::setShape (shape 2).
    private static final int SAND_PARTICLES = 1200;
    // Hourglass geometry — must mirror flip_solver.cpp constants exactly.
    private static final float SAND_NECK_HALF_W = 1.9f;
    private static final float SAND_NECK_HALF_H = 1.6f;
    private static final float SAND_MARGIN_Y = 10.0f;
    private static final float SAND_WIDTH_RATIO = 0.36f;
    // Heart outline: traced from the same implicit curve the solver uses.
    // Ribbon widths are in NORMALISED heart units (1 unit = 0.40 * screenWidth
    // pixels on both axes), so the rim has uniform thickness on screen.
    private static final int HEART_EDGE_SEGMENTS = 200;
    private static final float HEART_EDGE_CORE_HALF = 0.010f;
    private static final float HEART_EDGE_GLOW_HALF = 0.040f;
    // Up to four simultaneous ripples in 2D.
    private static final int MAX_RIPPLES = 4;
    private static final long RIPPLE_LIFETIME_NS = 2_600_000_000L;

    public static final int VIEW_2D = 0;
    public static final int VIEW_3D = 1;

    private static final String VERTEX_SHADER_2D =
            "attribute vec2 aPos;\n" +
            "attribute float aSpeed;\n" +
            "uniform vec2 uDomain;\n" +
            "uniform float uPointSize;\n" +
            "uniform float uTime;\n" +
            "varying float vSpeed;\n" +
            "varying float vPhase;\n" +
            "varying float vTwinkle;\n" +
            "void main() {\n" +
            "  vec2 ndc = (aPos / uDomain) * 2.0 - 1.0;\n" +
            "  gl_Position = vec4(ndc, 0.0, 1.0);\n" +
            "  vPhase = dot(aPos, vec2(0.30, 0.18));\n" +
            "  vTwinkle = 0.78 + 0.22 * sin(uTime * 2.6 + vPhase);\n" +
            "  gl_PointSize = uPointSize * (0.9 + 0.25 * vTwinkle);\n" +
            "  vSpeed = aSpeed;\n" +
            "}\n";

    private static final String VERTEX_SHADER_3D =
            "attribute vec3 aPos;\n" +
            "attribute float aSpeed;\n" +
            "uniform mat4 uMVP;\n" +
            "uniform float uPointSize;\n" +
            "uniform float uTime;\n" +
            "varying float vSpeed;\n" +
            "varying float vPhase;\n" +
            "varying float vTwinkle;\n" +
            "void main() {\n" +
            "  vec4 clip = uMVP * vec4(aPos, 1.0);\n" +
            "  gl_Position = clip;\n" +
            "  vPhase = dot(aPos, vec3(0.30, 0.18, 0.22));\n" +
            "  vTwinkle = 0.78 + 0.22 * sin(uTime * 2.6 + vPhase);\n" +
            // Perspective-scaled sprite: nearer particles render larger.
            "  float depth = max(clip.w, 0.35);\n" +
            "  gl_PointSize = clamp(uPointSize * (0.90 / depth), 1.0, 32.0)\n" +
            "                 * (0.9 + 0.25 * vTwinkle);\n" +
            "  vSpeed = aSpeed;\n" +
            "}\n";

    private static final String FRAGMENT_SHADER =
            "precision mediump float;\n" +
            "uniform float uTime;\n" +
            "uniform float uMode;\n" +
            "uniform float uAlpha;\n" +
            "varying float vSpeed;\n" +
            "varying float vPhase;\n" +
            "varying float vTwinkle;\n" +
            "void main() {\n" +
            "  vec2 p = gl_PointCoord - vec2(0.5);\n" +
            "  float r = length(p);\n" +
            "  if (r > 0.5) discard;\n" +
            "  float body = 1.0 - smoothstep(0.12, 0.46, r);\n" +
            "  float spec = 1.0 - smoothstep(0.0, 0.10, r);\n" +
            "  float sx = abs(p.x);\n" +
            "  float sy = abs(p.y);\n" +
            "  float beamX = (1.0 - smoothstep(0.0, 0.05, sy)) * (1.0 - smoothstep(0.10, 0.5, sx));\n" +
            "  float beamY = (1.0 - smoothstep(0.0, 0.05, sx)) * (1.0 - smoothstep(0.10, 0.5, sy));\n" +
            "  float spark = max(beamX, beamY);\n" +
            "  float hue = 0.5 + 0.5 * sin(vPhase + uTime * 0.8);\n" +
            "  vec3 bGem = mix(vec3(0.05, 0.32, 1.00), vec3(0.10, 0.62, 1.00), hue * 0.55);\n" +
            "  bGem = mix(bGem, vec3(0.45, 0.20, 1.00), pow(hue, 6.0) * 0.22);\n" +
            "  bGem = mix(bGem, vec3(0.75, 0.92, 1.00), clamp(vSpeed * 0.15, 0.0, 0.5));\n" +
            "  vec3 bSpec = vec3(0.80, 0.90, 1.00);\n" +
            "  vec3 rGem = mix(vec3(0.62, 0.02, 0.10), vec3(0.95, 0.10, 0.22), hue * 0.6);\n" +
            "  rGem = mix(rGem, vec3(1.00, 0.35, 0.28), pow(hue, 6.0) * 0.3);\n" +
            "  rGem = mix(rGem, vec3(1.00, 0.72, 0.70), clamp(vSpeed * 0.15, 0.0, 0.5));\n" +
            "  vec3 rSpec = vec3(1.00, 0.80, 0.82);\n" +
            "  vec3 gGem = mix(vec3(0.72, 0.34, 0.02), vec3(1.00, 0.76, 0.10), hue * 0.65);\n" +
            "  gGem = mix(gGem, vec3(1.00, 0.94, 0.54), pow(hue, 6.0) * 0.40);\n" +
            "  gGem = mix(gGem, vec3(1.00, 0.92, 0.62), clamp(vSpeed * 0.15, 0.0, 0.5));\n" +
            "  vec3 gSpec = vec3(1.00, 0.96, 0.78);\n" +
            "  float isHeart = step(0.5, uMode) * (1.0 - step(1.5, uMode));\n" +
            "  float isGold = step(1.5, uMode);\n" +
            "  vec3 gem = mix(mix(bGem, rGem, isHeart), gGem, isGold);\n" +
            "  vec3 specColor = mix(mix(bSpec, rSpec, isHeart), gSpec, isGold);\n" +
            "  float energy = (0.30 + body * 0.55 + spark * 0.85) * vTwinkle;\n" +
            "  vec3 color = gem * energy + specColor * spec * vTwinkle * 0.55;\n" +
            "  float alpha = clamp(body * 0.85 + spark * 0.9 + spec, 0.0, 1.0);\n" +
            "  gl_FragColor = vec4(color, alpha * uAlpha);\n" +
            "}\n";

    // Full-screen triangle; the fragment shader draws expanding ripple rings.
    private static final String RIPPLE_VERTEX_SHADER =
            "attribute vec2 aCorner;\n" +
            "varying vec2 vUv;\n" +
            "void main() {\n" +
            "  vUv = aCorner * 0.5 + 0.5;\n" +
            "  gl_Position = vec4(aCorner, 0.0, 1.0);\n" +
            "}\n";

    private static final String RIPPLE_FRAGMENT_SHADER =
            "precision mediump float;\n" +
            "varying vec2 vUv;\n" +
            "uniform vec4 uRipples[4];\n" +   // xy = centre uv, z = age(0..1), w = active
            "uniform float uAspect;\n" +
            "void main() {\n" +
            "  vec3 sum = vec3(0.0);\n" +
            "  float alpha = 0.0;\n" +
            "  for (int i = 0; i < 4; i++) {\n" +
            "    vec4 r = uRipples[i];\n" +
            "    if (r.w < 0.5) continue;\n" +
            "    vec2 d = vUv - r.xy;\n" +
            "    d.x *= uAspect;                       // correct for screen aspect\n" +
            "    float dist = length(d);\n" +
            "    float radius = r.z * 0.45;            // ring expands over life\n" +
            "    float ring = 1.0 - smoothstep(0.0, 0.035, abs(dist - radius));\n" +
            "    float fade = 1.0 - r.z;\n" +
            "    float glow = ring * fade;\n" +
            "    vec3 col = mix(vec3(0.20, 0.65, 1.0), vec3(0.75, 0.90, 1.0), ring);\n" +
            "    sum += col * glow;\n" +
            "    alpha += glow;\n" +
            "  }\n" +
            "  gl_FragColor = vec4(sum, clamp(alpha, 0.0, 1.0));\n" +
            "}\n";

    private static final String CUBE_VERTEX_SHADER =
            "attribute vec3 aPos;\n" +
            "uniform mat4 uMVP;\n" +
            "void main() {\n" +
            "  gl_Position = uMVP * vec4(aPos, 1.0);\n" +
            "}\n";

    private static final String CUBE_FRAGMENT_SHADER =
            "precision mediump float;\n" +
            "void main() {\n" +
            "  gl_FragColor = vec4(0.30, 0.62, 1.0, 0.55);\n" +
            "}\n";

    // Translucent coordinate reference planes. A flat tint per plane, with
    // the colour supplied as a uniform, so one program draws all three.
    private static final String PLANE_VERTEX_SHADER =
            "attribute vec3 aPos;\n" +
            "uniform mat4 uMVP;\n" +
            "void main() {\n" +
            "  gl_Position = uMVP * vec4(aPos, 1.0);\n" +
            "}\n";

    private static final String PLANE_FRAGMENT_SHADER =
            "precision mediump float;\n" +
            "uniform vec4 uColor;\n" +
            "void main() {\n" +
            "  gl_FragColor = uColor;\n" +
            "}\n";

    // 2D glass outline for the hourglass. Same grid-to-NDC mapping as the
    // particle shader, so the walls line up exactly with the FLIP domain.
    private static final String GLASS_VERTEX_SHADER =
            "attribute vec2 aPos;\n" +
            "uniform vec2 uDomain;\n" +
            "void main() {\n" +
            "  gl_Position = vec4((aPos / uDomain) * 2.0 - 1.0, 0.0, 1.0);\n" +
            "}\n";

    private static final String GLASS_FRAGMENT_SHADER =
            "precision mediump float;\n" +
            "uniform vec4 uColor;\n" +
            "void main() {\n" +
            "  gl_FragColor = uColor;\n" +
            "}\n";

    // Three reference planes on the back-bottom-left faces of the cube. Each
    // plane is perpendicular to one axis and tinted with that axis' colour,
    // so dragging the cube still lets you read the XYZ orientation at a glance.
    // Plane 0: YZ face at x=-0.5 -> X axis (red)
    // Plane 1: XZ face at y=-0.5 -> Y axis (green)
    // Plane 2: XY face at z=-0.5 -> Z axis (blue)
    private static final float[][] PLANE_COLORS = {
            {1.00f, 0.30f, 0.35f, 0.22f}, // X axis (YZ plane): red
            {0.25f, 0.95f, 0.50f, 0.22f}, // Y axis (XZ plane): green
            {1.00f, 0.72f, 0.18f, 0.22f}  // Z axis (XY plane): amber (not blue,
                                          //  which would blend into the fluid)
    };

    // 3 planes * 2 triangles * 3 vertices * 3 floats.
    private static final float[] CUBE_PLANES = buildCubePlanes();

    // 12 cube edges, 24 vertices, 3 floats each.
    private static final float[] CUBE_LINES = buildCubeLines();

    // Glass ribbon and wooden frame, in grid (x, y) coordinates.
    private static final float[] HOURGLASS_OUTLINE = buildHourglassOutline();
    private static final int HOURGLASS_OUTLINE_COUNT = HOURGLASS_OUTLINE.length / 2;
    private static final float[] HOURGLASS_FRAME = buildHourglassFrame();
    private static final int HOURGLASS_FRAME_COUNT = HOURGLASS_FRAME.length / 2;

    // Overlapping full-screen triangle covering the whole viewport.
    private static final float[] RIPPLE_TRIANGLE = {
            -1.0f, -1.0f,
             3.0f, -1.0f,
            -1.0f,  3.0f
    };

    private final float[] particleData = new float[PARTICLES * 3];
    // True 3D solver output: 4 floats (x, y, z, speed) per particle.
    private final float[] particleData3D = new float[PARTICLES * 4];
    private final float[] cubeParticleData = new float[PARTICLES * 4];
    private final FloatBuffer vertexBuffer;
    private final FloatBuffer cubeVertexBuffer;
    private final FloatBuffer cubeLineBuffer;
    private final FloatBuffer cubePlaneBuffer;
    private final FloatBuffer hourglassBuffer;
    private final FloatBuffer frameBuffer;

    private int program2D = 0;
    private int program3D = 0;
    private int cubeProgram = 0;
    private int rippleProgram = 0;
    private int planeProgram = 0;
    private int glassProgram = 0;

    // Self-contained billboard sprite for the classic invincibility star.
    private final StarSprite starSprite = new StarSprite();

    private int aPos2D = -1, aSpeed2D = -1, uDomain = -1;
    private int uPointSize2D = -1, uTime2D = -1, uMode2D = -1, uAlpha2D = -1;

    private int aPos3D = -1, aSpeed3D = -1, uMVP3D = -1;
    private int uPointSize3D = -1, uTime3D = -1, uMode3D = -1, uAlpha3D = -1;

    private int aCubePos = -1, uCubeMVP = -1;
    private int aPlanePos = -1, uPlaneMVP = -1, uPlaneColor = -1;
    private int aRippleCorner = -1, uRipples = -1, uRippleAspect = -1;
    private int aGlassPos = -1, uGlassDomain = -1, uGlassColor = -1;

    private int vbo2D = 0;
    private int vbo3D = 0;
    private int vboCubeLines = 0;
    private int vboRipple = 0;
    private int vboCubePlanes = 0;
    private int vboGlass = 0;
    private int vboFrame = 0;
    private int vboHeartEdge = 0;
    // Heart outline is rebuilt whenever aspect changes; count of strip vertices.
    private int heartEdgeVertexCount = 0;
    private final java.nio.FloatBuffer heartEdgeBuffer;

    private float surfaceY = 0.35f; // smoothed liquid surface in grid units

    private long handle = 0;
    private long handle3D = 0; // independent true-3D solver
    private volatile float gravityX = 0.0f;
    private volatile float gravityY = -1.0f;
    private volatile float gravityZ = 0.0f;
    private volatile int mode = 0; // 0 = blue rectangle, 1 = ruby heart
    private volatile int viewMode = VIEW_2D;
    private volatile float yaw = 26.0f;
    private volatile float pitch = -16.0f;

    private float screenAspect = 0.5f;
    private float viewportAspect = 0.5f;
    private float pointSize = 4.0f;
    private long lastFrameNanos = 0;

    private final float[] mvp = new float[16];

    // Ripple queue: each entry is {u, v, startTimeNs, active}. Stored on the
    // GL thread via addRipple() and consumed by draw2D().
    private final float[] ripples = new float[MAX_RIPPLES * 4];
    private final float[] rippleUniform = new float[MAX_RIPPLES * 4];
    private int nextRippleSlot = 0;

    public FluidRenderer() {
        ByteBuffer b2 = ByteBuffer.allocateDirect(particleData.length * 4);
        b2.order(ByteOrder.nativeOrder());
        vertexBuffer = b2.asFloatBuffer();

        ByteBuffer b3 = ByteBuffer.allocateDirect(cubeParticleData.length * 4);
        b3.order(ByteOrder.nativeOrder());
        cubeVertexBuffer = b3.asFloatBuffer();

        ByteBuffer bg = ByteBuffer.allocateDirect(HOURGLASS_OUTLINE.length * 4);
        bg.order(ByteOrder.nativeOrder());
        hourglassBuffer = bg.asFloatBuffer();
        hourglassBuffer.put(HOURGLASS_OUTLINE);
        hourglassBuffer.position(0);

        ByteBuffer bf = ByteBuffer.allocateDirect(HOURGLASS_FRAME.length * 4);
        bf.order(ByteOrder.nativeOrder());
        frameBuffer = bf.asFloatBuffer();
        frameBuffer.put(HOURGLASS_FRAME);
        frameBuffer.position(0);

        // Two heart ribbons (glow + core), each (SEGMENTS+1)*2 strip vertices.
        heartEdgeVertexCount = (HEART_EDGE_SEGMENTS + 1) * 2;
        ByteBuffer bh = ByteBuffer.allocateDirect(heartEdgeVertexCount * 2 * 2 * 4);
        bh.order(ByteOrder.nativeOrder());
        heartEdgeBuffer = bh.asFloatBuffer();

        ByteBuffer bl = ByteBuffer.allocateDirect(CUBE_LINES.length * 4);
        bl.order(ByteOrder.nativeOrder());
        cubeLineBuffer = bl.asFloatBuffer();
        cubeLineBuffer.put(CUBE_LINES);
        cubeLineBuffer.position(0);

        ByteBuffer bp = ByteBuffer.allocateDirect(CUBE_PLANES.length * 4);
        bp.order(ByteOrder.nativeOrder());
        cubePlaneBuffer = bp.asFloatBuffer();
        cubePlaneBuffer.put(CUBE_PLANES);
        cubePlaneBuffer.position(0);
    }

    public void setGravity(float gx, float gy) {
        this.gravityX = gx;
        this.gravityY = gy;
    }

    /** Set the full 3-axis gravity used by the true-3D solver. */
    public void setGravity3D(float gx, float gy, float gz) {
        this.gravityX = gx;
        this.gravityY = gy;
        this.gravityZ = gz;
    }

    /** Queue a 2D ripple at a touch point given in screen pixels (top-left origin). */
    public void addRipple(float pixelX, float pixelY, int viewWidth, int viewHeight) {
        if (viewWidth <= 0 || viewHeight <= 0) return;
        int slot = nextRippleSlot % MAX_RIPPLES;
        nextRippleSlot++;
        ripples[slot * 4] = pixelX / viewWidth;             // u: 0..1 left to right
        ripples[slot * 4 + 1] = 1.0f - pixelY / viewHeight;  // v: flip to GL bottom-up
        ripples[slot * 4 + 2] = System.nanoTime();
        ripples[slot * 4 + 3] = 1.0f;                        // active
    }

    public void reset() {
        if (handle != 0) {
            FluidNative.nativeReset(handle);
        }
        if (handle3D != 0) {
            FluidNative.nativeReset3D(handle3D);
        }
    }

    /** Switch container shape: 0 = rectangle (blue), 1 = heart, 2 = hourglass. */
    public void setShape(int shape) {
        if (shape < 0 || shape > 2) return;
        mode = shape;
        if (handle != 0) {
            FluidNative.nativeSetShape(handle, shape);
        }
    }

    /** Switch view: 0 = flat 2D, 1 = pseudo-3D cube. */
    public void setViewMode(int view) {
        viewMode = (view == VIEW_3D) ? VIEW_3D : VIEW_2D;
        if (viewMode == VIEW_3D) {
            // Present a pleasant three-quarter view on entry. A shallower
            // pitch keeps the bottom (where liquid settles) more face-on.
            yaw = 20.0f;
            pitch = -10.0f;
        }
    }

    public int getViewMode() {
        return viewMode;
    }

    /** Orbit the 3D cube by a drag delta in pixels. */
    public void rotateView(float dx, float dy) {
        if (viewMode != VIEW_3D) return;
        yaw = (yaw + dx * 0.38f) % 360.0f;
        pitch += dy * 0.38f;
        if (pitch > 80.0f) pitch = 80.0f;
        if (pitch < -80.0f) pitch = -80.0f;
    }

    public void release() {
        if (handle != 0) {
            FluidNative.nativeDestroy(handle);
            handle = 0;
        }
        if (handle3D != 0) {
            FluidNative.nativeDestroy3D(handle3D);
            handle3D = 0;
        }
        starSprite.release();
        int[] buffers = new int[]{vbo2D, vbo3D, vboCubeLines, vboRipple,
                vboCubePlanes, vboGlass, vboFrame, vboHeartEdge};
        GLES20.glDeleteBuffers(8, buffers, 0);
        vbo2D = 0;
        vbo3D = 0;
        vboCubeLines = 0;
        vboRipple = 0;
        vboCubePlanes = 0;
        vboGlass = 0;
        vboFrame = 0;
        vboHeartEdge = 0;
    }

    @Override
    public void onSurfaceCreated(GL10 gl, EGLConfig config) {
        program2D = createProgram(VERTEX_SHADER_2D, FRAGMENT_SHADER);
        program3D = createProgram(VERTEX_SHADER_3D, FRAGMENT_SHADER);
        cubeProgram = createProgram(CUBE_VERTEX_SHADER, CUBE_FRAGMENT_SHADER);
        planeProgram = createProgram(PLANE_VERTEX_SHADER, PLANE_FRAGMENT_SHADER);
        rippleProgram = createProgram(RIPPLE_VERTEX_SHADER, RIPPLE_FRAGMENT_SHADER);
        glassProgram = createProgram(GLASS_VERTEX_SHADER, GLASS_FRAGMENT_SHADER);
        // A recreated EGL context invalidates the star's old program/VBO/texture
        // handles. Drop them so the sprite rebuilds against the current context
        // instead of drawing with stale (or aliased) object names.
        starSprite.reset();
        starSprite.create();

        aPos2D = GLES20.glGetAttribLocation(program2D, "aPos");
        aSpeed2D = GLES20.glGetAttribLocation(program2D, "aSpeed");
        uDomain = GLES20.glGetUniformLocation(program2D, "uDomain");
        uPointSize2D = GLES20.glGetUniformLocation(program2D, "uPointSize");
        uTime2D = GLES20.glGetUniformLocation(program2D, "uTime");
        uMode2D = GLES20.glGetUniformLocation(program2D, "uMode");
        uAlpha2D = GLES20.glGetUniformLocation(program2D, "uAlpha");

        aPos3D = GLES20.glGetAttribLocation(program3D, "aPos");
        aSpeed3D = GLES20.glGetAttribLocation(program3D, "aSpeed");
        uMVP3D = GLES20.glGetUniformLocation(program3D, "uMVP");
        uPointSize3D = GLES20.glGetUniformLocation(program3D, "uPointSize");
        uTime3D = GLES20.glGetUniformLocation(program3D, "uTime");
        uMode3D = GLES20.glGetUniformLocation(program3D, "uMode");
        uAlpha3D = GLES20.glGetUniformLocation(program3D, "uAlpha");

        aCubePos = GLES20.glGetAttribLocation(cubeProgram, "aPos");
        uCubeMVP = GLES20.glGetUniformLocation(cubeProgram, "uMVP");

        aPlanePos = GLES20.glGetAttribLocation(planeProgram, "aPos");
        uPlaneMVP = GLES20.glGetUniformLocation(planeProgram, "uMVP");
        uPlaneColor = GLES20.glGetUniformLocation(planeProgram, "uColor");

        aRippleCorner = GLES20.glGetAttribLocation(rippleProgram, "aCorner");
        uRipples = GLES20.glGetUniformLocation(rippleProgram, "uRipples[0]");
        uRippleAspect = GLES20.glGetUniformLocation(rippleProgram, "uAspect");

        aGlassPos = GLES20.glGetAttribLocation(glassProgram, "aPos");
        uGlassDomain = GLES20.glGetUniformLocation(glassProgram, "uDomain");
        uGlassColor = GLES20.glGetUniformLocation(glassProgram, "uColor");

        GLES20.glClearColor(0.03f, 0.04f, 0.09f, 1.0f);
        GLES20.glDisable(GLES20.GL_DEPTH_TEST);
        GLES20.glEnable(GLES20.GL_BLEND);

        int[] buffers = new int[8];
        GLES20.glGenBuffers(8, buffers, 0);
        vbo2D = buffers[0];
        vbo3D = buffers[1];
        vboCubeLines = buffers[2];
        vboRipple = buffers[3];
        vboCubePlanes = buffers[4];
        vboGlass = buffers[5];
        vboFrame = buffers[6];
        vboHeartEdge = buffers[7];

        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vbo2D);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, particleData.length * 4, null,
                GLES20.GL_DYNAMIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vbo3D);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, cubeParticleData.length * 4, null,
                GLES20.GL_DYNAMIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboCubeLines);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, CUBE_LINES.length * 4,
                cubeLineBuffer, GLES20.GL_STATIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboCubePlanes);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, CUBE_PLANES.length * 4,
                cubePlaneBuffer, GLES20.GL_STATIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboRipple);
        FloatBuffer rippleFb = ByteBuffer.allocateDirect(RIPPLE_TRIANGLE.length * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
        rippleFb.put(RIPPLE_TRIANGLE);
        rippleFb.position(0);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, RIPPLE_TRIANGLE.length * 4,
                rippleFb, GLES20.GL_STATIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboGlass);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, HOURGLASS_OUTLINE.length * 4,
                hourglassBuffer, GLES20.GL_STATIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboFrame);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, HOURGLASS_FRAME.length * 4,
                frameBuffer, GLES20.GL_STATIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);
        updateHeartEdge(screenAspect);

        if (handle == 0) {
            handle = FluidNative.nativeCreate(GRID_X, GRID_Y, PARTICLES);
            FluidNative.nativeSetAspect(handle, screenAspect);
            if (mode != 0) {
                FluidNative.nativeSetShape(handle, mode);
            }
        }
        if (handle3D == 0) {
            handle3D = FluidNative.nativeCreate3D(GRID_3D, PARTICLES);
        }
        lastFrameNanos = 0;
    }

    @Override
    public void onSurfaceChanged(GL10 gl, int width, int height) {
        GLES20.glViewport(0, 0, width, height);
        pointSize = Math.max(1.5f, (width / (float) GRID_X) * 0.87f);
        if (height > 0) {
            screenAspect = (float) width / (float) height;
            viewportAspect = screenAspect;
            updateHeartEdge(screenAspect);
            if (handle != 0) {
                FluidNative.nativeSetAspect(handle, screenAspect);
                if (mode != 0) {
                    FluidNative.nativeReset(handle);
                }
            }
        }
    }

    @Override
    public void onDrawFrame(GL10 gl) {
        long now = System.nanoTime();
        float frameScale = 1.0f;
        if (lastFrameNanos != 0) {
            frameScale = (now - lastFrameNanos) / 16666667.0f;
            if (frameScale < 0.5f) frameScale = 0.5f;
            if (frameScale > 2.0f) frameScale = 2.0f;
        }
        lastFrameNanos = now;

        final float forceScale = 0.18f;
        if (viewMode == VIEW_3D) {
            // True 3D: dedicated cube-grid solver with full 3-axis gravity.
            // The flat 2D solver (rectangle + heart) is not stepped here, so
            // its state stays frozen while the 3D view is active.
            if (handle3D != 0) {
                FluidNative.nativeStep3D(
                        handle3D,
                        gravityX * forceScale,
                        gravityY * forceScale,
                        gravityZ * forceScale,
                        frameScale);
                FluidNative.nativeGetParticles3D(handle3D, particleData3D);
                // Surface height for the lucky star. The 3D grid is cubic, so
                // map its y (0..GRID_3D) into the 2D GRID_Y scale the sprite uses.
                float top = 0f;
                for (int i = 0; i < PARTICLES; i++) {
                    float y = particleData3D[i * 4 + 1] * (GRID_Y / (float) GRID_3D);
                    if (y > top) top = y;
                }
                surfaceY += (top - surfaceY) * 0.12f;
            }
        } else if (handle != 0) {
            // Flat 2D: rectangle / heart / hourglass FLIP pipeline.
            FluidNative.nativeStep(
                    handle,
                    gravityX * forceScale,
                    gravityY * forceScale,
                    frameScale);
            FluidNative.nativeGetParticles(handle, particleData);
            // Track the liquid surface (top of the particle mass) so the
            // lucky star can float half-submerged on it. Heart mode parks its
            // inactive particles at -100, so only scan the active subset.
            final int active = (mode == 1) ? HEART_PARTICLES
                    : (mode == 2) ? SAND_PARTICLES : PARTICLES;
            float top = 0f;
            for (int i = 0; i < active; i++) {
                float y = particleData[i * 3 + 1];
                if (y > top) top = y;
            }
            surfaceY += (top - surfaceY) * 0.12f;
        }

        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);
        if (viewMode == VIEW_3D) {
            draw3D(now);
        } else {
            draw2D(now);
        }
        // The lucky star is drawn inside draw3D, before the fluid particles,
        // so the liquid layers over it and it reads as submerged.
        // The flat 2D view never shows the star, and ruby-heart mode stays clean.
    }

    /** Draw the wooden frame and the glass ribbon behind the golden sand. */
    private void drawGlassOutline() {
        GLES20.glUseProgram(glassProgram);
        GLES20.glUniform2f(uGlassDomain, GRID_X, GRID_Y);
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA);
        GLES20.glEnableVertexAttribArray(aGlassPos);

        GLES20.glUniform4f(uGlassColor, 0.46f, 0.27f, 0.11f, 0.92f);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboFrame);
        GLES20.glVertexAttribPointer(aGlassPos, 2, GLES20.GL_FLOAT, false, 8, 0);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, HOURGLASS_FRAME_COUNT);

        GLES20.glUniform4f(uGlassColor, 1.0f, 0.86f, 0.42f, 0.80f);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboGlass);
        GLES20.glVertexAttribPointer(aGlassPos, 2, GLES20.GL_FLOAT, false, 8, 0);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, HOURGLASS_OUTLINE_COUNT);

        GLES20.glDisableVertexAttribArray(aGlassPos);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);
    }

    /** Soft ruby glow plus a bright inner rim hugging the heart boundary. */
    private void drawHeartEdge() {
        if (vboHeartEdge == 0 || heartEdgeVertexCount == 0) return;
        GLES20.glUseProgram(glassProgram);
        GLES20.glUniform2f(uGlassDomain, GRID_X, GRID_Y);
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboHeartEdge);
        GLES20.glEnableVertexAttribArray(aGlassPos);
        GLES20.glVertexAttribPointer(aGlassPos, 2, GLES20.GL_FLOAT, false, 8, 0);

        // Wide, low-alpha glow behind.
        GLES20.glUniform4f(uGlassColor, 1.0f, 0.28f, 0.42f, 0.30f);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, heartEdgeVertexCount);
        // Thin bright rim on top.
        GLES20.glUniform4f(uGlassColor, 1.0f, 0.72f, 0.80f, 0.95f);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, heartEdgeVertexCount,
                heartEdgeVertexCount);

        GLES20.glDisableVertexAttribArray(aGlassPos);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);
    }

    private void draw2D(long now) {
        if (mode == 2) drawGlassOutline();
        GLES20.glUseProgram(program2D);
        GLES20.glUniform2f(uDomain, GRID_X, GRID_Y);
        GLES20.glUniform1f(uPointSize2D, pointSize);
        GLES20.glUniform1f(uTime2D, now / 1_000_000_000.0f);
        GLES20.glUniform1f(uMode2D, mode);
        GLES20.glUniform1f(uAlpha2D, 1.0f);
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA);

        vertexBuffer.clear();
        vertexBuffer.put(particleData);
        vertexBuffer.position(0);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vbo2D);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, particleData.length * 4,
                vertexBuffer, GLES20.GL_DYNAMIC_DRAW);

        GLES20.glEnableVertexAttribArray(aPos2D);
        GLES20.glVertexAttribPointer(aPos2D, 2, GLES20.GL_FLOAT, false, 12, 0);
        GLES20.glEnableVertexAttribArray(aSpeed2D);
        GLES20.glVertexAttribPointer(aSpeed2D, 1, GLES20.GL_FLOAT, false, 12, 8);

        int drawCount = (mode == 1) ? HEART_PARTICLES
                : (mode == 2) ? SAND_PARTICLES : PARTICLES;
        GLES20.glDrawArrays(GLES20.GL_POINTS, 0, drawCount);

        GLES20.glDisableVertexAttribArray(aPos2D);
        GLES20.glDisableVertexAttribArray(aSpeed2D);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);

        if (mode == 1) drawHeartEdge();
        drawRipples(now);
    }

    private void drawRipples(long now) {
        // Expire finished ripples and pack the live ones into the uniform array
        // as {u, v, age01, active}. Additive blending gives a soft glow.
        boolean any = false;
        for (int i = 0; i < MAX_RIPPLES; i++) {
            int o = i * 4;
            if (ripples[o + 3] < 0.5f) {
                rippleUniform[o + 3] = 0.0f;
                continue;
            }
            long age = now - (long) ripples[o + 2];
            if (age < 0 || age >= RIPPLE_LIFETIME_NS) {
                ripples[o + 3] = 0.0f;
                rippleUniform[o + 3] = 0.0f;
                continue;
            }
            rippleUniform[o] = ripples[o];
            rippleUniform[o + 1] = ripples[o + 1];
            rippleUniform[o + 2] = age / (float) RIPPLE_LIFETIME_NS;
            rippleUniform[o + 3] = 1.0f;
            any = true;
        }
        if (!any) return;

        GLES20.glUseProgram(rippleProgram);
        GLES20.glUniform4fv(uRipples, MAX_RIPPLES, rippleUniform, 0);
        GLES20.glUniform1f(uRippleAspect, viewportAspect);
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE); // additive glow

        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboRipple);
        GLES20.glEnableVertexAttribArray(aRippleCorner);
        GLES20.glVertexAttribPointer(aRippleCorner, 2, GLES20.GL_FLOAT, false, 8, 0);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, 3);
        GLES20.glDisableVertexAttribArray(aRippleCorner);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);

        // Restore the normal blend state for the next frame.
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA);
    }

    private void draw3D(long now) {
        // Map true-3D solver positions into the unit cube. All three axes are
        // real physics now: x/y/z come from the 3D FLIP solver, not a fake
        // depth layer. The 4th component carries speed for shimmer.
        for (int i = 0; i < PARTICLES; i++) {
            int s = i * 4;
            int d = i * 4;
            cubeParticleData[d] = particleData3D[s] / GRID_3D - 0.5f;
            cubeParticleData[d + 1] = particleData3D[s + 1] / GRID_3D - 0.5f;
            cubeParticleData[d + 2] = particleData3D[s + 2] / GRID_3D - 0.5f;
            cubeParticleData[d + 3] = particleData3D[s + 3];
        }

        float[] eye = {0.0f, 0.0f, 2.85f};
        float[] center = {0.0f, 0.0f, 0.0f};
        float[] up = {0.0f, 1.0f, 0.0f};
        float[] proj = new float[16];
        float[] view = new float[16];
        float[] model = new float[16];
        float[] rotY = new float[16];
        float[] rotX = new float[16];
        float[] pv = new float[16];

        setPerspective(proj, 45.0f, viewportAspect, 0.1f, 100.0f);
        setLookAt(view, eye, center, up);
        setIdentity(rotY);
        setRotateY(rotY, yaw);
        setIdentity(rotX);
        setRotateX(rotX, pitch);
        multiply(model, rotY, rotX);
        multiply(pv, proj, view);
        multiply(mvp, pv, model);

        // Draw the glass-like cube frame first, then additive particles.
        GLES20.glUseProgram(cubeProgram);
        GLES20.glUniformMatrix4fv(uCubeMVP, 1, false, mvp, 0);
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboCubeLines);
        GLES20.glEnableVertexAttribArray(aCubePos);
        GLES20.glVertexAttribPointer(aCubePos, 3, GLES20.GL_FLOAT, false, 12, 0);
        GLES20.glDrawArrays(GLES20.GL_LINES, 0, 24);
        GLES20.glDisableVertexAttribArray(aCubePos);

        // Draw three translucent coordinate planes on the far faces of the
        // cube (red=YZ/X, green=XZ/Y, blue=XY/Z) as an orientation reference.
        // Drawn before the star and particles so the liquid layers on top.
        GLES20.glUseProgram(planeProgram);
        GLES20.glUniformMatrix4fv(uPlaneMVP, 1, false, mvp, 0);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboCubePlanes);
        GLES20.glEnableVertexAttribArray(aPlanePos);
        GLES20.glVertexAttribPointer(aPlanePos, 3, GLES20.GL_FLOAT, false, 12, 0);
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA);
        for (int p = 0; p < 3; p++) {
            float[] col = PLANE_COLORS[p];
            GLES20.glUniform4f(uPlaneColor, col[0], col[1], col[2], col[3]);
            GLES20.glDrawArrays(GLES20.GL_TRIANGLES, p * 6, 6);
        }
        GLES20.glDisableVertexAttribArray(aPlanePos);

        // Draw the invincibility-star sprite into the fluid volume BEFORE the
        // particles. The liquid is then blended on top of it, so the star
        // appears half-submerged inside the flow instead of floating in front.
        if (mode == 0) {
            final float t = now / 1_000_000_000.0f;
            float worldY = surfaceY / GRID_Y - 0.5f - 0.22f
                    + (float) Math.sin(t * 1.6) * 0.02f;
            GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA);
            starSprite.draw(mvp, worldY, viewportAspect, now);
        }

        GLES20.glUseProgram(program3D);
        GLES20.glUniformMatrix4fv(uMVP3D, 1, false, mvp, 0);
        GLES20.glUniform1f(uPointSize3D, pointSize * 1.5f);
        GLES20.glUniform1f(uTime3D, now / 1_000_000_000.0f);
        GLES20.glUniform1f(uMode3D, mode);
        GLES20.glUniform1f(uAlpha3D, 0.85f);
        // Alpha blending (not additive): overlapping particles can no longer
        // accumulate past white and form a bright, jumping clump.
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA);

        cubeVertexBuffer.clear();
        cubeVertexBuffer.put(cubeParticleData);
        cubeVertexBuffer.position(0);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vbo3D);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, cubeParticleData.length * 4,
                cubeVertexBuffer, GLES20.GL_DYNAMIC_DRAW);

        GLES20.glEnableVertexAttribArray(aPos3D);
        GLES20.glVertexAttribPointer(aPos3D, 3, GLES20.GL_FLOAT, false, 16, 0);
        GLES20.glEnableVertexAttribArray(aSpeed3D);
        GLES20.glVertexAttribPointer(aSpeed3D, 1, GLES20.GL_FLOAT, false, 16, 12);

        GLES20.glDrawArrays(GLES20.GL_POINTS, 0, PARTICLES);

        GLES20.glDisableVertexAttribArray(aPos3D);
        GLES20.glDisableVertexAttribArray(aSpeed3D);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);
    }

    private static float[] buildCubePlanes() {
        // Each plane is two triangles on the far faces of the cube so they
        // frame the liquid from behind rather than cutting through it.
        // Plane 0 (YZ, x=-0.5): the four corners at x=-0.5.
        // Plane 1 (XZ, y=-0.5): the four corners at y=-0.5.
        // Plane 2 (XY, z=-0.5): the four corners at z=-0.5.
        final float[] v = {
                // YZ plane at x = -0.5
                -0.5f, -0.5f, -0.5f,  -0.5f,  0.5f, -0.5f,  -0.5f,  0.5f,  0.5f,
                -0.5f, -0.5f, -0.5f,  -0.5f,  0.5f,  0.5f,  -0.5f, -0.5f,  0.5f,
                // XZ plane at y = -0.5
                -0.5f, -0.5f, -0.5f,   0.5f, -0.5f, -0.5f,   0.5f, -0.5f,  0.5f,
                -0.5f, -0.5f, -0.5f,   0.5f, -0.5f,  0.5f,  -0.5f, -0.5f,  0.5f,
                // XY plane at z = -0.5
                -0.5f, -0.5f, -0.5f,  -0.5f,  0.5f, -0.5f,   0.5f,  0.5f, -0.5f,
                -0.5f, -0.5f, -0.5f,   0.5f,  0.5f, -0.5f,   0.5f, -0.5f, -0.5f
        };
        return v;
    }

    private static float[] buildCubeLines() {
        float[] c = {
                -0.5f, -0.5f, -0.5f,
                 0.5f, -0.5f, -0.5f,
                 0.5f,  0.5f, -0.5f,
                -0.5f,  0.5f, -0.5f,
                -0.5f, -0.5f,  0.5f,
                 0.5f, -0.5f,  0.5f,
                 0.5f,  0.5f,  0.5f,
                -0.5f,  0.5f,  0.5f
        };
        int[] e = {
                0, 1, 1, 2, 2, 3, 3, 0,
                4, 5, 5, 6, 6, 7, 7, 4,
                0, 4, 1, 5, 2, 6, 3, 7
        };
        float[] out = new float[e.length * 3];
        for (int i = 0; i < e.length; i++) {
            out[i * 3] = c[e[i] * 3];
            out[i * 3 + 1] = c[e[i] * 3 + 1];
            out[i * 3 + 2] = c[e[i] * 3 + 2];
        }
        return out;
    }

    /** Mirror of FlipSolver::hourglassHalfWidth — kept in grid units. */
    private static float sandHalfWidth(float y) {
        final float neckY = GRID_Y * 0.5f;
        final float ay = Math.abs(y - neckY);
        if (ay <= SAND_NECK_HALF_H) return SAND_NECK_HALF_W;
        final float span = GRID_Y * 0.5f - SAND_MARGIN_Y - SAND_NECK_HALF_H;
        float t = (ay - SAND_NECK_HALF_H) / (span > 0.1f ? span : 1.0f);
        if (t < 0.0f) t = 0.0f;
        if (t > 1.0f) t = 1.0f;
        final float maxHalf = GRID_X * SAND_WIDTH_RATIO;
        float flare;
        if (t < 0.7f) {
            flare = (float) Math.sin((t / 0.7f) * Math.PI * 0.5f);
        } else {
            float u = (t - 0.7f) / 0.3f;
            flare = 1.0f - 0.22f * u * u;
        }
        return SAND_NECK_HALF_W + (maxHalf - SAND_NECK_HALF_W) * flare;
    }

    /** Glass wall as a thin ribbon (inner/outer edge pairs) for visible thickness. */
    private static float[] buildHourglassOutline() {
        final float cx = GRID_X * 0.5f;
        final float topY = GRID_Y - SAND_MARGIN_Y;
        final float bottomY = SAND_MARGIN_Y;
        java.util.ArrayList<Float> centre = new java.util.ArrayList<>();
        for (float y = topY; y > bottomY; y -= 0.65f) {
            centre.add(cx + sandHalfWidth(y));
            centre.add(y);
        }
        centre.add(cx + sandHalfWidth(bottomY));
        centre.add(bottomY);
        for (float y = bottomY; y < topY; y += 0.65f) {
            centre.add(cx - sandHalfWidth(y));
            centre.add(y);
        }
        centre.add(cx - sandHalfWidth(topY));
        centre.add(topY);

        final int n = centre.size() / 2;
        final float halfThickness = 0.28f;
        float[] out = new float[(n + 1) * 4];
        for (int i = 0; i < n; i++) {
            final float px = centre.get(i * 2);
            final float py = centre.get(i * 2 + 1);
            final int prev = ((i - 1 + n) % n) * 2;
            final int next = ((i + 1) % n) * 2;
            float tx = centre.get(next) - centre.get(prev);
            float ty = centre.get(next + 1) - centre.get(prev + 1);
            final float tl = (float) Math.sqrt(tx * tx + ty * ty);
            if (tl > 1e-5f) { tx /= tl; ty /= tl; }
            else { tx = 0.0f; ty = 1.0f; }
            // Clockwise path: (-ty, tx) points out of the glass.
            final float nx = -ty, ny = tx;
            final int o = i * 4;
            out[o]     = px - nx * halfThickness;
            out[o + 1] = py - ny * halfThickness;
            out[o + 2] = px + nx * halfThickness;
            out[o + 3] = py + ny * halfThickness;
        }
        System.arraycopy(out, 0, out, n * 4, 4); // close the strip
        return out;
    }

    /** Wooden frame: top/bottom plates and two side posts, as TRIANGLES. */
    private static float[] buildHourglassFrame() {
        final float cx = GRID_X * 0.5f;
        final float topY = GRID_Y - SAND_MARGIN_Y;
        final float bottomY = SAND_MARGIN_Y;
        final float maxHalf = GRID_X * SAND_WIDTH_RATIO;
        final float rimHalf = SAND_NECK_HALF_W
                + (maxHalf - SAND_NECK_HALF_W) * 0.78f;
        final float frameHalf = rimHalf + 1.6f;
        final float plateH = 2.2f;
        final float postW = 0.8f;
        final float[] rects = {
                cx - frameHalf, topY, cx + frameHalf, topY + plateH,
                cx - frameHalf, bottomY - plateH, cx + frameHalf, bottomY,
                cx - frameHalf, bottomY, cx - frameHalf + postW, topY,
                cx + frameHalf - postW, bottomY, cx + frameHalf, topY
        };
        java.util.ArrayList<Float> v = new java.util.ArrayList<>();
        for (int i = 0; i < rects.length; i += 4) {
            final float x0 = rects[i], y0 = rects[i + 1];
            final float x1 = rects[i + 2], y1 = rects[i + 3];
            v.add(x0); v.add(y0); v.add(x1); v.add(y0); v.add(x1); v.add(y1);
            v.add(x0); v.add(y0); v.add(x1); v.add(y1); v.add(x0); v.add(y1);
        }
        float[] out = new float[v.size()];
        for (int i = 0; i < out.length; i++) out[i] = v.get(i);
        return out;
    }

    /** Implicit heart field in normalised space: (x^2+y^2-1)^3 - x^2 y^3. */
    private static float heartFieldNorm(float x, float y) {
        final float r2 = x * x + y * y - 1.0f;
        return r2 * r2 * r2 - x * x * y * y * y;
    }

    /**
     * Build one heart-edge ribbon as a TRIANGLE_STRIP, in grid (x,y) coords.
     * The boundary is traced by polar bisection on the solver's implicit curve,
     * then offset along its normal in NORMALISED space so the rim stays an even
     * width on screen, and finally mapped into the grid with the same transform
     * the solver uses (heartScales / heartToNorm) so it hugs the fluid exactly.
     */
    private static float[] buildHeartRibbon(float aspect, float halfThickness) {
        final int n = HEART_EDGE_SEGMENTS;
        final float[] centre = new float[n * 2];
        for (int i = 0; i < n; i++) {
            final double theta = 2.0 * Math.PI * i / n;
            final float dx = (float) Math.cos(theta);
            final float dy = (float) Math.sin(theta);
            float lo = 0.0f, hi = 2.5f;
            for (int k = 0; k < 40; k++) {
                final float mid = (lo + hi) * 0.5f;
                if (heartFieldNorm(dx * mid, dy * mid) < 0.0f) lo = mid;
                else hi = mid;
            }
            final float r = (lo + hi) * 0.5f;
            centre[i * 2] = dx * r;
            centre[i * 2 + 1] = dy * r;
        }

        final float scaleX = GRID_X * 0.40f;
        final float scaleY = scaleX * aspect * (GRID_Y / (float) GRID_X);
        final float cx = GRID_X * 0.5f;
        final float cy = GRID_Y * 0.5f + 1.0f;

        final float[] out = new float[(n + 1) * 2 * 2];
        for (int i = 0; i <= n; i++) {
            final int idx = i % n;
            final float px = centre[idx * 2];
            final float py = centre[idx * 2 + 1];
            final int prev = ((idx - 1 + n) % n) * 2;
            final int next = ((idx + 1) % n) * 2;
            float tx = centre[next] - centre[prev];
            float ty = centre[next + 1] - centre[prev + 1];
            final float tl = (float) Math.sqrt(tx * tx + ty * ty);
            if (tl > 1e-6f) { tx /= tl; ty /= tl; }
            else { tx = 0.0f; ty = 1.0f; }
            final float nx = -ty, ny = tx;
            final int o = i * 4;
            out[o]     = cx + (px - nx * halfThickness) * scaleX;
            out[o + 1] = cy + (py - ny * halfThickness) * scaleY;
            out[o + 2] = cx + (px + nx * halfThickness) * scaleX;
            out[o + 3] = cy + (py + ny * halfThickness) * scaleY;
        }
        return out;
    }

    /** Rebuild the two heart-edge ribbons for the current viewport aspect. */
    private void updateHeartEdge(float aspect) {
        if (vboHeartEdge == 0 || aspect <= 0.0f) return;
        final float[] glow = buildHeartRibbon(aspect, HEART_EDGE_GLOW_HALF);
        final float[] core = buildHeartRibbon(aspect, HEART_EDGE_CORE_HALF);
        heartEdgeBuffer.clear();
        heartEdgeBuffer.put(glow);
        heartEdgeBuffer.put(core);
        heartEdgeBuffer.position(0);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboHeartEdge);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER,
                heartEdgeVertexCount * 2 * 2 * 4, heartEdgeBuffer,
                GLES20.GL_STATIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);
    }

    private static void setIdentity(float[] m) {
        m[0] = 1; m[1] = 0; m[2] = 0; m[3] = 0;
        m[4] = 0; m[5] = 1; m[6] = 0; m[7] = 0;
        m[8] = 0; m[9] = 0; m[10] = 1; m[11] = 0;
        m[12] = 0; m[13] = 0; m[14] = 0; m[15] = 1;
    }

    private static void setPerspective(float[] m, float fovyDeg, float aspect,
                                       float near, float far) {
        float f = (float) (1.0 / Math.tan(Math.toRadians(fovyDeg) / 2.0));
        m[0] = f / aspect; m[1] = 0; m[2] = 0; m[3] = 0;
        m[4] = 0; m[5] = f; m[6] = 0; m[7] = 0;
        m[8] = 0; m[9] = 0;
        m[10] = (far + near) / (near - far); m[11] = -1;
        m[12] = 0; m[13] = 0;
        m[14] = (2 * far * near) / (near - far); m[15] = 0;
    }

    private static void setLookAt(float[] m, float[] eye, float[] center, float[] up) {
        float zx = eye[0] - center[0], zy = eye[1] - center[1], zz = eye[2] - center[2];
        float zl = (float) Math.sqrt(zx * zx + zy * zy + zz * zz);
        zx /= zl; zy /= zl; zz /= zl;
        float xx = up[1] * zz - up[2] * zy;
        float xy = up[2] * zx - up[0] * zz;
        float xz = up[0] * zy - up[1] * zx;
        float xl = (float) Math.sqrt(xx * xx + xy * xy + xz * xz);
        xx /= xl; xy /= xl; xz /= xl;
        float yx = zy * xz - zz * xy;
        float yy = zz * xx - zx * xz;
        float yz = zx * xy - zy * xx;
        m[0] = xx; m[1] = yx; m[2] = zx; m[3] = 0;
        m[4] = xy; m[5] = yy; m[6] = zy; m[7] = 0;
        m[8] = xz; m[9] = yz; m[10] = zz; m[11] = 0;
        m[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
        m[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
        m[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
        m[15] = 1;
    }

    private static void setRotateY(float[] m, float deg) {
        double r = Math.toRadians(deg);
        float c = (float) Math.cos(r);
        float s = (float) Math.sin(r);
        m[0] = c; m[1] = 0; m[2] = -s; m[3] = 0;
        m[4] = 0; m[5] = 1; m[6] = 0; m[7] = 0;
        m[8] = s; m[9] = 0; m[10] = c; m[11] = 0;
        m[12] = 0; m[13] = 0; m[14] = 0; m[15] = 1;
    }

    private static void setRotateX(float[] m, float deg) {
        double r = Math.toRadians(deg);
        float c = (float) Math.cos(r);
        float s = (float) Math.sin(r);
        m[0] = 1; m[1] = 0; m[2] = 0; m[3] = 0;
        m[4] = 0; m[5] = c; m[6] = s; m[7] = 0;
        m[8] = 0; m[9] = -s; m[10] = c; m[11] = 0;
        m[12] = 0; m[13] = 0; m[14] = 0; m[15] = 1;
    }

    /** out = a * b, column-major 4x4. */
    private static void multiply(float[] out, float[] a, float[] b) {
        float[] t = new float[16];
        for (int col = 0; col < 4; col++) {
            for (int row = 0; row < 4; row++) {
                t[col * 4 + row] =
                        a[row] * b[col * 4] +
                        a[4 + row] * b[col * 4 + 1] +
                        a[8 + row] * b[col * 4 + 2] +
                        a[12 + row] * b[col * 4 + 3];
            }
        }
        System.arraycopy(t, 0, out, 0, 16);
    }

    private static int createProgram(String vertexSource, String fragmentSource) {
        int vertexShader = compileShader(GLES20.GL_VERTEX_SHADER, vertexSource);
        int fragmentShader = compileShader(GLES20.GL_FRAGMENT_SHADER, fragmentSource);
        int prog = GLES20.glCreateProgram();
        GLES20.glAttachShader(prog, vertexShader);
        GLES20.glAttachShader(prog, fragmentShader);
        GLES20.glLinkProgram(prog);
        int[] linked = new int[1];
        GLES20.glGetProgramiv(prog, GLES20.GL_LINK_STATUS, linked, 0);
        if (linked[0] == 0) {
            String log = GLES20.glGetProgramInfoLog(prog);
            throw new RuntimeException("Failed to link GL program: " + log);
        }
        return prog;
    }

    private static int compileShader(int type, String source) {
        int shader = GLES20.glCreateShader(type);
        GLES20.glShaderSource(shader, source);
        GLES20.glCompileShader(shader);
        int[] compiled = new int[1];
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, compiled, 0);
        if (compiled[0] == 0) {
            String log = GLES20.glGetShaderInfoLog(shader);
            throw new RuntimeException("Failed to compile shader: " + log);
        }
        return shader;
    }
}
