package com.appdev.flipfluid;

import android.opengl.GLES20;
import android.opengl.GLSurfaceView;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

/** OpenGL ES 2.0 renderer that steps the FLIP solver and draws its particles. */
public class FluidRenderer implements GLSurfaceView.Renderer {

    public static final int GRID_X = 48;
    public static final int GRID_Y = 72;
    public static final int PARTICLES = 4200;

    private static final String VERTEX_SHADER =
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
            // Continuous spatial phase: neighbouring particles twinkle in
            // sequence, so light waves flow through the liquid instead of
            // turning into random per-frame noise.
            "  vPhase = dot(aPos, vec2(0.30, 0.18));\n" +
            "  vTwinkle = 0.78 + 0.22 * sin(uTime * 2.6 + vPhase);\n" +
            "  gl_PointSize = uPointSize * (0.9 + 0.25 * vTwinkle);\n" +
            "  vSpeed = aSpeed;\n" +
            "}\n";

    private static final String FRAGMENT_SHADER =
            "precision mediump float;\n" +
            "uniform float uTime;\n" +
            "uniform float uMode;\n" +
            "varying float vSpeed;\n" +
            "varying float vPhase;\n" +
            "varying float vTwinkle;\n" +
            "void main() {\n" +
            "  vec2 p = gl_PointCoord - vec2(0.5);\n" +
            "  float r = length(p);\n" +
            "  if (r > 0.5) discard;\n" +
            // Crystal body, bright specular core and a four-point star flare.
            "  float body = 1.0 - smoothstep(0.12, 0.46, r);\n" +
            "  float spec = 1.0 - smoothstep(0.0, 0.10, r);\n" +
            "  float sx = abs(p.x);\n" +
            "  float sy = abs(p.y);\n" +
            "  float beamX = (1.0 - smoothstep(0.0, 0.05, sy)) * (1.0 - smoothstep(0.10, 0.5, sx));\n" +
            "  float beamY = (1.0 - smoothstep(0.0, 0.05, sx)) * (1.0 - smoothstep(0.10, 0.5, sy));\n" +
            "  float spark = max(beamX, beamY);\n" +
            // Two gem palettes: blue (normal) and ruby (heart mode).
            "  float hue = 0.5 + 0.5 * sin(vPhase + uTime * 0.8);\n" +
            // Blue palette.
            "  vec3 bGem = mix(vec3(0.05, 0.32, 1.00), vec3(0.10, 0.62, 1.00), hue * 0.55);\n" +
            "  bGem = mix(bGem, vec3(0.45, 0.20, 1.00), pow(hue, 6.0) * 0.22);\n" +
            "  bGem = mix(bGem, vec3(0.75, 0.92, 1.00), clamp(vSpeed * 0.15, 0.0, 0.5));\n" +
            "  vec3 bSpec = vec3(0.80, 0.90, 1.00);\n" +
            // Ruby palette: deep crimson body, bright red/pink highlights.
            "  vec3 rGem = mix(vec3(0.62, 0.02, 0.10), vec3(0.95, 0.10, 0.22), hue * 0.6);\n" +
            "  rGem = mix(rGem, vec3(1.00, 0.35, 0.28), pow(hue, 6.0) * 0.3);\n" +
            "  rGem = mix(rGem, vec3(1.00, 0.72, 0.70), clamp(vSpeed * 0.15, 0.0, 0.5));\n" +
            "  vec3 rSpec = vec3(1.00, 0.80, 0.82);\n" +
            "  vec3 gem = mix(bGem, rGem, uMode);\n" +
            "  vec3 specColor = mix(bSpec, rSpec, uMode);\n" +
            "  float energy = (0.30 + body * 0.55 + spark * 0.85) * vTwinkle;\n" +
            "  vec3 color = gem * energy + specColor * spec * vTwinkle * 0.55;\n" +
            "  float alpha = clamp(body * 0.85 + spark * 0.9 + spec, 0.0, 1.0);\n" +
            "  gl_FragColor = vec4(color, alpha);\n" +
            "}\n";

    private final float[] particleData = new float[PARTICLES * 3];
    private final FloatBuffer vertexBuffer;

    private int program = 0;
    private int aPos = -1;
    private int aSpeed = -1;
    private int uDomain = -1;
    private int uPointSize = -1;
    private int uTime = -1;
    private int uMode = -1;
    private int vbo = 0;

    private long handle = 0;
    private volatile float gravityX = 0.0f;
    private volatile float gravityY = -1.0f;
    private volatile int mode = 0; // 0 = blue rectangle, 1 = ruby heart
    private float screenAspect = 0.5f; // width / height; set in onSurfaceChanged
    private float pointSize = 4.0f;
    private long lastFrameNanos = 0;

    public FluidRenderer() {
        ByteBuffer buffer = ByteBuffer.allocateDirect(particleData.length * 4);
        buffer.order(ByteOrder.nativeOrder());
        vertexBuffer = buffer.asFloatBuffer();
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

    public void release() {
        if (handle != 0) {
            FluidNative.nativeDestroy(handle);
            handle = 0;
        }
        if (vbo != 0) {
            int[] buffers = new int[]{vbo};
            GLES20.glDeleteBuffers(1, buffers, 0);
            vbo = 0;
        }
    }

    @Override
    public void onSurfaceCreated(GL10 gl, EGLConfig config) {
        program = createProgram(VERTEX_SHADER, FRAGMENT_SHADER);
        aPos = GLES20.glGetAttribLocation(program, "aPos");
        aSpeed = GLES20.glGetAttribLocation(program, "aSpeed");
        uDomain = GLES20.glGetUniformLocation(program, "uDomain");
        uPointSize = GLES20.glGetUniformLocation(program, "uPointSize");
        uTime = GLES20.glGetUniformLocation(program, "uTime");
        uMode = GLES20.glGetUniformLocation(program, "uMode");

        GLES20.glClearColor(0.03f, 0.04f, 0.09f, 1.0f);
        GLES20.glDisable(GLES20.GL_DEPTH_TEST);
        GLES20.glEnable(GLES20.GL_BLEND);
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA);

        // Create a real vertex buffer object. The previous code used VBO-style
        // offsets in glVertexAttribPointer without ever binding a buffer, which
        // makes the Adreno driver read from address 0 and crash with SIGSEGV.
        int[] buffers = new int[1];
        GLES20.glGenBuffers(1, buffers, 0);
        vbo = buffers[0];
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vbo);
        GLES20.glBufferData(
                GLES20.GL_ARRAY_BUFFER,
                particleData.length * 4,
                null,
                GLES20.GL_DYNAMIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);

        if (handle == 0) {
            handle = FluidNative.nativeCreate(GRID_X, GRID_Y, PARTICLES);
            FluidNative.nativeSetAspect(handle, screenAspect);
            // Apply a mode requested before the surface was ready.
            if (mode != 0) {
                FluidNative.nativeSetShape(handle, mode);
            }
        }
        lastFrameNanos = 0;
    }

    @Override
    public void onSurfaceChanged(GL10 gl, int width, int height) {
        GLES20.glViewport(0, 0, width, height);
        // Particle render radius reduced to ~1/3 of the previous size.
        pointSize = Math.max(1.5f, (width / (float) GRID_X) * 0.87f);

        // The grid is stretched over the whole viewport, so tell the solver
        // the screen aspect ratio to keep the heart from looking like a stripe.
        if (height > 0) {
            screenAspect = (float) width / (float) height;
            if (handle != 0) {
                FluidNative.nativeSetAspect(handle, screenAspect);
                if (mode == 1) {
                    // Re-scatter particles into the newly shaped heart.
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
            // Gravity in the solver is expressed in grid cells per frame^2.
            // In heart mode we heavily reduce gravity so the ruby particles
            // stay spread across the heart instead of collapsing to the cusp.
            final float forceScale = (mode == 1) ? 0.012f : 0.18f;
            FluidNative.nativeStep(
                    handle,
                    gravityX * forceScale,
                    gravityY * forceScale,
                    frameScale);
            FluidNative.nativeGetParticles(handle, particleData);
        }

        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);
        GLES20.glUseProgram(program);
        GLES20.glUniform2f(uDomain, GRID_X, GRID_Y);
        GLES20.glUniform1f(uPointSize, pointSize);
        GLES20.glUniform1f(uTime, now / 1_000_000_000.0f);
        GLES20.glUniform1f(uMode, mode);

        // Upload this frame's particle data into the VBO (3 floats per
        // particle: x, y, speed), then point attributes at VBO byte offsets.
        vertexBuffer.clear();
        vertexBuffer.put(particleData);
        vertexBuffer.position(0);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vbo);
        GLES20.glBufferData(
                GLES20.GL_ARRAY_BUFFER,
                particleData.length * 4,
                vertexBuffer,
                GLES20.GL_DYNAMIC_DRAW);

        GLES20.glEnableVertexAttribArray(aPos);
        GLES20.glVertexAttribPointer(aPos, 2, GLES20.GL_FLOAT, false, 12, 0);
        GLES20.glEnableVertexAttribArray(aSpeed);
        GLES20.glVertexAttribPointer(aSpeed, 1, GLES20.GL_FLOAT, false, 12, 8);

        GLES20.glDrawArrays(GLES20.GL_POINTS, 0, PARTICLES);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);

        GLES20.glDisableVertexAttribArray(aPos);
        GLES20.glDisableVertexAttribArray(aSpeed);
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
