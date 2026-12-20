package com.appdev.flipfluid;

import android.opengl.GLES20;
import android.opengl.GLSurfaceView;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayList;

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
    public static final int PARTICLES = 4200;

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
            "  vec3 gem = mix(bGem, rGem, uMode);\n" +
            "  vec3 specColor = mix(bSpec, rSpec, uMode);\n" +
            "  float energy = (0.30 + body * 0.55 + spark * 0.85) * vTwinkle;\n" +
            "  vec3 color = gem * energy + specColor * spec * vTwinkle * 0.55;\n" +
            "  float alpha = clamp(body * 0.85 + spark * 0.9 + spec, 0.0, 1.0);\n" +
            "  gl_FragColor = vec4(color, alpha * uAlpha);\n" +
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

    // Golden lucky star: a real extruded 3D five-pointed star with front,
    // back and side faces. Normals drive diffuse + specular lighting so the
    // solid shows genuine depth as it spins and as the cube is orbited.
    private static final String STAR_VERTEX_SHADER =
            "attribute vec3 aPos;\n" +
            "attribute vec3 aNormal;\n" +
            "uniform mat4 uMVP;\n" +
            "varying vec3 vNormal;\n" +
            "varying float vFacing;\n" +
            "varying vec2 vLocal;\n" +
            "void main() {\n" +
            "  gl_Position = uMVP * vec4(aPos, 1.0);\n" +
            "  vNormal = aNormal;\n" +
            "  vFacing = aNormal.z;\n" +
            "  vLocal = aPos.xy;\n" +
            "}\n";

    private static final String STAR_FRAGMENT_SHADER =
            "precision mediump float;\n" +
            "uniform float uTime;\n" +
            "varying vec3 vNormal;\n" +
            "varying float vFacing;\n" +
            "varying vec2 vLocal;\n" +
            "void main() {\n" +
            "  vec3 N = normalize(vNormal);\n" +
            "  vec3 L = normalize(vec3(0.45, 0.75, 0.62));\n" +
            "  float diff = max(dot(N, L), 0.0);\n" +
            "  float spec = pow(max(dot(N, normalize(L + vec3(0.0, 0.0, 1.0))), 0.0), 24.0);\n" +
            "  float pulse = 0.92 + 0.08 * sin(uTime * 2.2);\n" +
            "  vec3 gold = vec3(1.0, 0.72, 0.12);\n" +
            "  vec3 bright = vec3(1.0, 0.96, 0.62);\n" +
            "  float front = smoothstep(-0.2, 0.6, vFacing);\n" +
            // Keep every face golden and self-lit; lighting only adds depth.
            "  vec3 col = gold * (0.85 + 0.45 * diff)\n" +
            "           + bright * spec * 1.0\n" +
            "           + bright * front * 0.22;\n" +
            // Classic Mario invincibility star: two tall dark eyes with a
            // white vertical glint, and NO mouth. Front (+Z) face only.
            "  float faceAlpha = smoothstep(0.55, 0.85, vFacing);\n" +
            "  vec2 e1 = (vLocal - vec2(-0.26, 0.12)) / vec2(0.115, 0.21);\n" +
            "  vec2 e2 = (vLocal - vec2( 0.26, 0.12)) / vec2(0.115, 0.21);\n" +
            "  float eye = max(1.0 - smoothstep(0.90, 1.06, length(e1)),\n" +
            "                  1.0 - smoothstep(0.90, 1.06, length(e2)));\n" +
            "  eye *= faceAlpha;\n" +
            // Bright vertical highlight inside each eye (the "shiny" look).
            "  vec2 g1 = (vLocal - vec2(-0.26, 0.17)) / vec2(0.035, 0.12);\n" +
            "  vec2 g2 = (vLocal - vec2( 0.26, 0.17)) / vec2(0.035, 0.12);\n" +
            "  float glint = max(1.0 - smoothstep(0.85, 1.1, length(g1)),\n" +
            "                    1.0 - smoothstep(0.85, 1.1, length(g2)));\n" +
            "  glint *= faceAlpha;\n" +
            "  col = mix(col, vec3(0.10, 0.05, 0.02), eye);\n" +
            "  col = mix(col, vec3(1.0, 0.98, 0.92), glint);\n" +
            "  gl_FragColor = vec4(col * pulse, 1.0);\n" +
            "}\n";

    // Soft additive halo behind the solid star, so it still reads as glowing.
    private static final String GLOW_VERTEX_SHADER =
            "attribute vec2 aCorner;\n" +
            "uniform vec2 uCenter;\n" +
            "uniform float uSize;\n" +
            "uniform float uAspect;\n" +
            "varying vec2 vUv;\n" +
            "void main() {\n" +
            "  vUv = aCorner;\n" +
            "  vec2 off = aCorner * uSize;\n" +
            "  off.x /= uAspect;\n" +
            "  gl_Position = vec4(uCenter + off, 0.0, 1.0);\n" +
            "}\n";

    private static final String GLOW_FRAGMENT_SHADER =
            "precision mediump float;\n" +
            "uniform float uTime;\n" +
            "varying vec2 vUv;\n" +
            "void main() {\n" +
            "  vec2 p = vUv;\n" +
            "  float r = length(p);\n" +
            "  float halo = exp(-r * r * 5.0) * 0.4;\n" +
            "  float fx = exp(-abs(p.y) * 22.0) * exp(-abs(p.x) * 3.0);\n" +
            "  float fy = exp(-abs(p.x) * 22.0) * exp(-abs(p.y) * 3.0);\n" +
            "  float flare = max(fx, fy) * 0.38;\n" +
            "  float pulse = 0.85 + 0.15 * sin(uTime * 2.2);\n" +
            "  vec3 gold = vec3(1.0, 0.72, 0.22);\n" +
            "  gl_FragColor = vec4(gold * (halo + flare) * pulse, 1.0);\n" +
            "}\n";

    private static final float[] STAR_QUAD = {
            -1f, -1f,
             1f, -1f,
            -1f,  1f,
             1f,  1f
    };

    // Extruded star mesh: interleaved position(3) + normal(3), non-indexed.
    private static final float[] STAR_MESH = buildStarMesh();
    private static final int STAR_MESH_VERTICES = STAR_MESH.length / 6;

    // 12 cube edges, 24 vertices, 3 floats each.
    private static final float[] CUBE_LINES = buildCubeLines();

    private final float[] particleData = new float[PARTICLES * 3];
    private final float[] cubeParticleData = new float[PARTICLES * 4];
    private final float[] particleZ = new float[PARTICLES];
    private final FloatBuffer vertexBuffer;
    private final FloatBuffer cubeVertexBuffer;
    private final FloatBuffer cubeLineBuffer;

    private int program2D = 0;
    private int program3D = 0;
    private int cubeProgram = 0;
    private int starProgram = 0;
    private int glowProgram = 0;

    private int aPos2D = -1, aSpeed2D = -1, uDomain = -1;
    private int uPointSize2D = -1, uTime2D = -1, uMode2D = -1, uAlpha2D = -1;

    private int aPos3D = -1, aSpeed3D = -1, uMVP3D = -1;
    private int uPointSize3D = -1, uTime3D = -1, uMode3D = -1, uAlpha3D = -1;

    private int aCubePos = -1, uCubeMVP = -1;

    private int aStarPos = -1, aStarNormal = -1, uStarMVP = -1, uStarTime = -1;
    private int aGlowCorner = -1, uGlowCenter = -1, uGlowSize = -1;
    private int uGlowAspect = -1, uGlowTime = -1;

    private int vbo2D = 0;
    private int vbo3D = 0;
    private int vboCubeLines = 0;
    private int vboStarMesh = 0;
    private int vboGlow = 0;

    private final FloatBuffer starMeshBuffer;
    private final FloatBuffer glowQuadBuffer;
    private float surfaceY = 0.35f; // smoothed liquid surface in grid units

    private long handle = 0;
    private volatile float gravityX = 0.0f;
    private volatile float gravityY = -1.0f;
    private volatile int mode = 0; // 0 = blue rectangle, 1 = ruby heart
    private volatile int viewMode = VIEW_2D;
    private volatile float yaw = 26.0f;
    private volatile float pitch = -16.0f;

    private float screenAspect = 0.5f;
    private float viewportAspect = 0.5f;
    private float pointSize = 4.0f;
    private long lastFrameNanos = 0;

    private final float[] mvp = new float[16];

    public FluidRenderer() {
        ByteBuffer b2 = ByteBuffer.allocateDirect(particleData.length * 4);
        b2.order(ByteOrder.nativeOrder());
        vertexBuffer = b2.asFloatBuffer();

        ByteBuffer b3 = ByteBuffer.allocateDirect(cubeParticleData.length * 4);
        b3.order(ByteOrder.nativeOrder());
        cubeVertexBuffer = b3.asFloatBuffer();

        ByteBuffer bl = ByteBuffer.allocateDirect(CUBE_LINES.length * 4);
        bl.order(ByteOrder.nativeOrder());
        cubeLineBuffer = bl.asFloatBuffer();
        cubeLineBuffer.put(CUBE_LINES);
        cubeLineBuffer.position(0);

        ByteBuffer sm = ByteBuffer.allocateDirect(STAR_MESH.length * 4);
        sm.order(ByteOrder.nativeOrder());
        starMeshBuffer = sm.asFloatBuffer();
        starMeshBuffer.put(STAR_MESH);
        starMeshBuffer.position(0);

        ByteBuffer bg = ByteBuffer.allocateDirect(STAR_QUAD.length * 4);
        bg.order(ByteOrder.nativeOrder());
        glowQuadBuffer = bg.asFloatBuffer();
        glowQuadBuffer.put(STAR_QUAD);
        glowQuadBuffer.position(0);

        // Stable pseudo-random depth per particle so the fluid occupies a
        // volume instead of collapsing into a single flat sheet.
        for (int i = 0; i < PARTICLES; i++) {
            double h = Math.sin(i * 12.9898 + 78.233) * 43758.5453;
            h = h - Math.floor(h);
            particleZ[i] = (float) (h - 0.5) * 0.92f;
        }
    }

    public void setGravity(float gx, float gy) {
        this.gravityX = gx;
        this.gravityY = gy;
    }

    public void reset() {
        if (handle != 0) {
            FluidNative.nativeReset(handle);
        }
    }

    /** Switch container shape: 0 = rectangle (blue), 1 = heart (ruby). */
    public void setShape(int shape) {
        if (shape != 0 && shape != 1) return;
        mode = shape;
        if (handle != 0) {
            FluidNative.nativeSetShape(handle, shape);
        }
    }

    /** Switch view: 0 = flat 2D, 1 = pseudo-3D cube. */
    public void setViewMode(int view) {
        viewMode = (view == VIEW_3D) ? VIEW_3D : VIEW_2D;
        if (viewMode == VIEW_3D) {
            // Present a pleasant three-quarter view on entry.
            yaw = 26.0f;
            pitch = -16.0f;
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
        int[] buffers = new int[]{vbo2D, vbo3D, vboCubeLines, vboStarMesh, vboGlow};
        GLES20.glDeleteBuffers(5, buffers, 0);
        vbo2D = 0;
        vbo3D = 0;
        vboCubeLines = 0;
        vboStarMesh = 0;
        vboGlow = 0;
    }

    @Override
    public void onSurfaceCreated(GL10 gl, EGLConfig config) {
        program2D = createProgram(VERTEX_SHADER_2D, FRAGMENT_SHADER);
        program3D = createProgram(VERTEX_SHADER_3D, FRAGMENT_SHADER);
        cubeProgram = createProgram(CUBE_VERTEX_SHADER, CUBE_FRAGMENT_SHADER);
        starProgram = createProgram(STAR_VERTEX_SHADER, STAR_FRAGMENT_SHADER);
        glowProgram = createProgram(GLOW_VERTEX_SHADER, GLOW_FRAGMENT_SHADER);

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

        aStarPos = GLES20.glGetAttribLocation(starProgram, "aPos");
        aStarNormal = GLES20.glGetAttribLocation(starProgram, "aNormal");
        uStarMVP = GLES20.glGetUniformLocation(starProgram, "uMVP");
        uStarTime = GLES20.glGetUniformLocation(starProgram, "uTime");

        aGlowCorner = GLES20.glGetAttribLocation(glowProgram, "aCorner");
        uGlowCenter = GLES20.glGetUniformLocation(glowProgram, "uCenter");
        uGlowSize = GLES20.glGetUniformLocation(glowProgram, "uSize");
        uGlowAspect = GLES20.glGetUniformLocation(glowProgram, "uAspect");
        uGlowTime = GLES20.glGetUniformLocation(glowProgram, "uTime");

        GLES20.glClearColor(0.03f, 0.04f, 0.09f, 1.0f);
        GLES20.glDisable(GLES20.GL_DEPTH_TEST);
        GLES20.glEnable(GLES20.GL_BLEND);

        int[] buffers = new int[5];
        GLES20.glGenBuffers(5, buffers, 0);
        vbo2D = buffers[0];
        vbo3D = buffers[1];
        vboCubeLines = buffers[2];
        vboStarMesh = buffers[3];
        vboGlow = buffers[4];

        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vbo2D);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, particleData.length * 4, null,
                GLES20.GL_DYNAMIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vbo3D);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, cubeParticleData.length * 4, null,
                GLES20.GL_DYNAMIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboCubeLines);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, CUBE_LINES.length * 4,
                cubeLineBuffer, GLES20.GL_STATIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboStarMesh);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, STAR_MESH.length * 4,
                starMeshBuffer, GLES20.GL_STATIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboGlow);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, STAR_QUAD.length * 4,
                glowQuadBuffer, GLES20.GL_STATIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);

        if (handle == 0) {
            handle = FluidNative.nativeCreate(GRID_X, GRID_Y, PARTICLES);
            FluidNative.nativeSetAspect(handle, screenAspect);
            if (mode != 0) {
                FluidNative.nativeSetShape(handle, mode);
            }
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
            if (handle != 0) {
                FluidNative.nativeSetAspect(handle, screenAspect);
                if (mode == 1) {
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

        if (handle != 0) {
            final float forceScale = (mode == 1) ? 0.012f : 0.18f;
            FluidNative.nativeStep(
                    handle,
                    gravityX * forceScale,
                    gravityY * forceScale,
                    frameScale);
            FluidNative.nativeGetParticles(handle, particleData);
            // Track the liquid surface (top of the particle mass) so the
            // lucky star can float half-submerged on it. Use a high percentile
            // rather than the raw max to ignore a few stray splashes.
            float top = 0f;
            for (int i = 0; i < PARTICLES; i++) {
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
        // so the additive liquid layers over it and it reads as submerged.
        // The flat 2D view never shows the star, and ruby-heart mode stays clean.
    }

    private void drawStar(long now) {
        final float t = now / 1_000_000_000.0f;

        // Build the star's own world transform in the cube's local space.
        // It sits slightly BELOW the tracked liquid surface so the additive
        // particles drawn afterwards wash over it, reading as half-submerged
        // inside the flow instead of a decal pasted in front of it.
        float worldY = surfaceY / GRID_Y - 0.5f - 0.22f
                + (float) Math.sin(t * 1.6) * 0.02f;
        float starScale = 0.038f;
        float[] baseMVP = mvp;

        // Gentle sway instead of a full spin: keeps the smiley facing the
        // camera while still revealing the solid's thickness and lit sides.
        float spin = 28.0f * (float) Math.sin(t * 0.6);
        float tilt = -12.0f + (float) Math.sin(t * 0.7) * 6.0f;
        float[] ry = new float[16];
        float[] rx = new float[16];
        setIdentity(ry);
        setRotateY(ry, spin);
        setIdentity(rx);
        setRotateX(rx, tilt);
        float[] rot = new float[16];
        multiply(rot, ry, rx);

        float[] trans = new float[16];
        setIdentity(trans);
        trans[12] = 0f;
        trans[13] = worldY;
        trans[14] = 0f;
        float[] scale = new float[16];
        setIdentity(scale);
        scale[0] = starScale;
        scale[5] = starScale;
        scale[10] = starScale;

        float[] model = new float[16];
        float[] tmp = new float[16];
        multiply(tmp, trans, rot);
        multiply(model, tmp, scale);
        float[] starMVP = new float[16];
        multiply(starMVP, baseMVP, model);

        // Project the star centre and its local axes to NDC so the halo sits
        // exactly behind the solid star in both 2D and 3D views.
        float[] c = projectNdc(starMVP, 0f, 0f, 0f);
        float[] ax = projectNdc(starMVP, 1f, 0f, 0f);
        float[] ay = projectNdc(starMVP, 0f, 1f, 0f);
        float haloX = c[0];
        float haloY = c[1];
        float haloSize = Math.max(
                Math.abs(ax[0] - c[0]) + Math.abs(ax[1] - c[1]),
                Math.abs(ay[0] - c[0]) + Math.abs(ay[1] - c[1])) * 1.15f;
        if (haloSize < 0.05f) haloSize = 0.1f;
        if (haloSize > 0.5f) haloSize = 0.5f;

        // Soft additive halo first (behind the solid), then the lit solid star.
        GLES20.glUseProgram(glowProgram);
        GLES20.glUniform2f(uGlowCenter, haloX, haloY);
        GLES20.glUniform1f(uGlowSize, haloSize);
        GLES20.glUniform1f(uGlowAspect, viewportAspect);
        GLES20.glUniform1f(uGlowTime, t);
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboGlow);
        GLES20.glEnableVertexAttribArray(aGlowCorner);
        GLES20.glVertexAttribPointer(aGlowCorner, 2, GLES20.GL_FLOAT, false, 8, 0);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        GLES20.glDisableVertexAttribArray(aGlowCorner);

        GLES20.glUseProgram(starProgram);
        GLES20.glUniformMatrix4fv(uStarMVP, 1, false, starMVP, 0);
        GLES20.glUniform1f(uStarTime, t);
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vboStarMesh);
        GLES20.glEnableVertexAttribArray(aStarPos);
        GLES20.glVertexAttribPointer(aStarPos, 3, GLES20.GL_FLOAT, false, 24, 0);
        GLES20.glEnableVertexAttribArray(aStarNormal);
        GLES20.glVertexAttribPointer(aStarNormal, 3, GLES20.GL_FLOAT, false, 24, 12);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, STAR_MESH_VERTICES);
        GLES20.glDisableVertexAttribArray(aStarPos);
        GLES20.glDisableVertexAttribArray(aStarNormal);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);
    }

    private void draw2D(long now) {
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

        GLES20.glDrawArrays(GLES20.GL_POINTS, 0, PARTICLES);

        GLES20.glDisableVertexAttribArray(aPos2D);
        GLES20.glDisableVertexAttribArray(aSpeed2D);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);
    }

    private void draw3D(long now) {
        // Map 2D solver positions into the unit cube: x/y normalised, z from
        // the stable per-particle depth layer.
        for (int i = 0; i < PARTICLES; i++) {
            int s = i * 3;
            int d = i * 4;
            cubeParticleData[d] = particleData[s] / GRID_X - 0.5f;
            cubeParticleData[d + 1] = particleData[s + 1] / GRID_Y - 0.5f;
            cubeParticleData[d + 2] = particleZ[i];
            cubeParticleData[d + 3] = particleData[s + 2];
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

        // Draw the golden star into the fluid volume BEFORE the additive
        // particles. The liquid is then blended on top of it, so the star
        // appears half-submerged inside the flow instead of floating in front.
        if (mode == 0) {
            drawStar(now);
        }

        GLES20.glUseProgram(program3D);
        GLES20.glUniformMatrix4fv(uMVP3D, 1, false, mvp, 0);
        GLES20.glUniform1f(uPointSize3D, pointSize * 0.85f);
        GLES20.glUniform1f(uTime3D, now / 1_000_000_000.0f);
        GLES20.glUniform1f(uMode3D, mode);
        GLES20.glUniform1f(uAlpha3D, 0.55f);
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE);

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

    /**
     * Builds a non-indexed extruded 5-point star. Each vertex is
     * position(3) + normal(3). Front/back faces are triangle fans; each rim
     * edge gets a side quad with an outward normal so the solid has visible
     * thickness when seen from an angle.
     */
    private static float[] buildStarMesh() {
        final int points = 10;
        final float outerR = 1.0f;
        final float innerR = 0.42f;
        final float depth = 0.24f;
        float[] ox = new float[points];
        float[] oy = new float[points];
        for (int i = 0; i < points; i++) {
            double ang = Math.toRadians(90.0 + i * 36.0);
            float r = (i % 2 == 0) ? outerR : innerR;
            ox[i] = (float) (Math.cos(ang) * r);
            oy[i] = (float) (Math.sin(ang) * r);
        }

        ArrayList<Float> v = new ArrayList<>();
        // Depth test is off, so draw order decides visibility. Paint the
        // BACK face first, then the sides, and the FRONT face LAST so the
        // smiley painted on the front is never overpainted by the back.
        // Back face (z = -depth), normal -Z.
        for (int i = 0; i < points; i++) {
            int j = (i + 1) % points;
            pushStarVertex(v, 0f, 0f, -depth, 0f, 0f, -1f);
            pushStarVertex(v, ox[j], oy[j], -depth, 0f, 0f, -1f);
            pushStarVertex(v, ox[i], oy[i], -depth, 0f, 0f, -1f);
        }
        // Side faces: outward normal from the rim edge direction.
        for (int i = 0; i < points; i++) {
            int j = (i + 1) % points;
            float dx = ox[j] - ox[i];
            float dy = oy[j] - oy[i];
            float len = (float) Math.sqrt(dx * dx + dy * dy);
            float nx = dy / len;
            float ny = -dx / len;
            pushStarVertex(v, ox[i], oy[i], depth, nx, ny, 0f);
            pushStarVertex(v, ox[j], oy[j], depth, nx, ny, 0f);
            pushStarVertex(v, ox[j], oy[j], -depth, nx, ny, 0f);
            pushStarVertex(v, ox[i], oy[i], depth, nx, ny, 0f);
            pushStarVertex(v, ox[j], oy[j], -depth, nx, ny, 0f);
            pushStarVertex(v, ox[i], oy[i], -depth, nx, ny, 0f);
        }
        // Front face (z = +depth), normal +Z — drawn LAST, carries the face.
        for (int i = 0; i < points; i++) {
            int j = (i + 1) % points;
            pushStarVertex(v, 0f, 0f, depth, 0f, 0f, 1f);
            pushStarVertex(v, ox[i], oy[i], depth, 0f, 0f, 1f);
            pushStarVertex(v, ox[j], oy[j], depth, 0f, 0f, 1f);
        }
        float[] out = new float[v.size()];
        for (int i = 0; i < v.size(); i++) out[i] = v.get(i);
        return out;
    }

    private static void pushStarVertex(ArrayList<Float> v, float x, float y, float z,
                                       float nx, float ny, float nz) {
        v.add(x); v.add(y); v.add(z);
        v.add(nx); v.add(ny); v.add(nz);
    }

    /** Projects a local point through a column-major MVP into NDC (x, y). */
    private static float[] projectNdc(float[] m, float x, float y, float z) {
        float cx = m[0] * x + m[4] * y + m[8] * z + m[12];
        float cy = m[1] * x + m[5] * y + m[9] * z + m[13];
        float cw = m[3] * x + m[7] * y + m[11] * z + m[15];
        if (cw < 0.0001f) cw = 0.0001f;
        return new float[]{cx / cw, cy / cw};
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
