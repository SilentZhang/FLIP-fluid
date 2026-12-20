package com.appdev.flipfluid;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RadialGradient;
import android.graphics.Shader;
import android.opengl.GLES20;
import android.opengl.GLUtils;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

/**
 * Self-contained 3D-oriented sprite of the classic Mario invincibility star.
 *
 * The star artwork is drawn once into a Bitmap with Canvas (yellow five-point
 * star, two tall dark eyes with white glints, no mouth) and uploaded as an
 * OpenGL texture. Unlike a camera-facing billboard, the quad lives in the
 * cube's local XY plane and is transformed by the caller's MVP, so it rotates
 * together with the cube and shows real foreshortening and side angles. A
 * gentle self-sway (in local space) keeps it lively even when the cube is still.
 *
 * The sprite owns all of its GL resources (program, VBO, texture) and is used
 * from the GL thread only, like the rest of the renderer.
 */
public class StarSprite {

    // Half-size of the star quad in cube-local units. Its on-screen size is
    // then derived naturally by the perspective MVP (near = larger).
    private static final float HALF_SIZE = 0.038f;

    private static final float SWAY_DEG = 16.0f;    // self-sway about local Y
    private static final float SWAY_SPEED = 1.1f;
    private static final float TILT_DEG = 7.0f;     // gentle tilt about local Z
    private static final float PULSE_AMT = 0.06f;   // breathing scale amount
    private static final float PULSE_SPEED = 2.2f;

    // Textured quad in local XY-plane; z=0 is added in the shader. The model
    // matrix (built per frame) places, scales and rotates it inside the cube.
    private static final String VERTEX_SHADER =
            "attribute vec2 aCorner;\n" +
            "uniform mat4 uMVP;\n" +
            "varying vec2 vTex;\n" +
            "void main() {\n" +
            "  gl_Position = uMVP * vec4(aCorner, 0.0, 1.0);\n" +
            "  vTex = vec2(aCorner.x * 0.5 + 0.5, 0.5 - aCorner.y * 0.5);\n" +
            "}\n";

    private static final String FRAGMENT_SHADER =
            "precision mediump float;\n" +
            "uniform sampler2D uTex;\n" +
            "varying vec2 vTex;\n" +
            "void main() {\n" +
            "  vec4 c = texture2D(uTex, vTex);\n" +
            "  if (c.a < 0.01) discard;\n" +
            "  gl_FragColor = c;\n" +
            "}\n";

    // Unit-quad corners in [-1,1], triangle strip order.
    private static final float[] QUAD = {
            -1f, -1f,
             1f, -1f,
            -1f,  1f,
             1f,  1f
    };

    private final FloatBuffer quadBuffer;

    private int program = 0;
    private int aCorner = -1;
    private int uMVP = -1;
    private int uTex = -1;
    private int vbo = 0;
    private int texture = 0;

    public StarSprite() {
        ByteBuffer bb = ByteBuffer.allocateDirect(QUAD.length * 4);
        bb.order(ByteOrder.nativeOrder());
        quadBuffer = bb.asFloatBuffer();
        quadBuffer.put(QUAD);
        quadBuffer.position(0);
    }

    /** Create GL resources. Must be called on the GL thread with a valid context. */
    public void create() {
        if (program != 0) return;
        program = createProgram(VERTEX_SHADER, FRAGMENT_SHADER);
        aCorner = GLES20.glGetAttribLocation(program, "aCorner");
        uMVP = GLES20.glGetUniformLocation(program, "uMVP");
        uTex = GLES20.glGetUniformLocation(program, "uTex");

        int[] b = new int[1];
        GLES20.glGenBuffers(1, b, 0);
        vbo = b[0];
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vbo);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, QUAD.length * 4,
                quadBuffer, GLES20.GL_STATIC_DRAW);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);

        int[] t = new int[1];
        GLES20.glGenTextures(1, t, 0);
        texture = t[0];
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        Bitmap bmp = makeStarBitmap();
        GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, bmp, 0);
        bmp.recycle();
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0);
    }

    /**
     * Draw the star as a cube-local 3D-oriented quad. Because its model matrix
     * is multiplied by the caller's cube MVP, the star turns with the cube and
     * shows real foreshortening instead of always facing the screen.
     *
     * @param mvp    column-major model-view-projection of the cube space
     * @param worldY local-space Y of the star centre inside the cube
     * @param aspect viewport aspect (unused; kept for API compatibility)
     * @param now    current time in nanoseconds (drives the self-sway)
     */
    public void draw(float[] mvp, float worldY, float aspect, long now) {
        if (program == 0) return;
        final float t = now / 1_000_000_000.0f;

        // Per-frame model matrix: translate to the surface, self-sway about
        // local Y, gentle tilt about local Z, then scale to the quad half-size.
        float sway = SWAY_DEG * (float) Math.sin(t * SWAY_SPEED);
        float tilt = TILT_DEG * (float) Math.sin(t * 0.73f + 1.1);
        float pulse = 1.0f + PULSE_AMT * (float) Math.sin(t * PULSE_SPEED);
        float s = HALF_SIZE * pulse;

        float[] ry = new float[16];
        float[] rz = new float[16];
        float[] rot = new float[16];
        setIdentity(ry);  setRotateY(ry, sway);
        setIdentity(rz);  setRotateZ(rz, tilt);
        multiply(rot, ry, rz);

        float[] sc = new float[16];
        setIdentity(sc);
        sc[0] = s; sc[5] = s; sc[10] = s;

        float[] trans = new float[16];
        setIdentity(trans);
        trans[13] = worldY;

        float[] tmp = new float[16];
        float[] model = new float[16];
        multiply(tmp, rot, sc);
        multiply(model, trans, tmp);

        float[] starMVP = new float[16];
        multiply(starMVP, mvp, model);

        GLES20.glUseProgram(program);
        GLES20.glUniformMatrix4fv(uMVP, 1, false, starMVP, 0);

        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture);
        GLES20.glUniform1i(uTex, 0);

        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vbo);
        GLES20.glEnableVertexAttribArray(aCorner);
        GLES20.glVertexAttribPointer(aCorner, 2, GLES20.GL_FLOAT, false, 8, 0);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        GLES20.glDisableVertexAttribArray(aCorner);
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0);
    }

    /** Release GL resources. Must be called on the GL thread. */
    public void release() {
        if (vbo != 0) {
            int[] b = {vbo};
            GLES20.glDeleteBuffers(1, b, 0);
            vbo = 0;
        }
        if (texture != 0) {
            int[] t = {texture};
            GLES20.glDeleteTextures(1, t, 0);
            texture = 0;
        }
        if (program != 0) {
            GLES20.glDeleteProgram(program);
            program = 0;
        }
    }

    /** Draw the classic invincibility star artwork into a transparent bitmap. */
    private static Bitmap makeStarBitmap() {
        final int S = 256;
        Bitmap bmp = Bitmap.createBitmap(S, S, Bitmap.Config.ARGB_8888);
        Canvas c = new Canvas(bmp);
        Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);

        float cx = S * 0.5f;
        float cy = S * 0.5f;
        float outer = S * 0.46f;
        float inner = outer * 0.45f;

        // Five-point star, top point up.
        Path star = new Path();
        for (int i = 0; i < 10; i++) {
            double ang = Math.toRadians(-90.0 + i * 36.0);
            float r = (i % 2 == 0) ? outer : inner;
            float x = cx + (float) (Math.cos(ang) * r);
            float y = cy + (float) (Math.sin(ang) * r);
            if (i == 0) star.moveTo(x, y);
            else star.lineTo(x, y);
        }
        star.close();

        // Bright golden body with a soft radial gradient for depth.
        RadialGradient g = new RadialGradient(
                cx - outer * 0.18f, cy - outer * 0.22f, outer * 1.15f,
                new int[]{0xFFFFF6B0, 0xFFFFD23A, 0xFFFFB300, 0xFFF08C00},
                new float[]{0f, 0.35f, 0.72f, 1f},
                Shader.TileMode.CLAMP);
        p.setShader(g);
        c.drawPath(star, p);
        p.setShader(null);

        // Two tall dark eyes, slightly above centre (classic Starman look).
        float eyeY = cy - S * 0.02f;
        float eyeDx = S * 0.115f;
        float eyeRx = S * 0.050f;
        float eyeRy = S * 0.135f;
        p.setColor(0xFF1B0E02);
        c.drawOval(cx - eyeDx - eyeRx, eyeY - eyeRy, cx - eyeDx + eyeRx, eyeY + eyeRy, p);
        c.drawOval(cx + eyeDx - eyeRx, eyeY - eyeRy, cx + eyeDx + eyeRx, eyeY + eyeRy, p);

        // White vertical glint inside each eye (upper portion).
        p.setColor(0xFFFFFFFF);
        float gx = S * 0.016f;
        float gy = S * 0.082f;
        float gyOff = -S * 0.025f;
        c.drawOval(cx - eyeDx - gx, eyeY + gyOff - gy, cx - eyeDx + gx, eyeY + gyOff + gy, p);
        c.drawOval(cx + eyeDx - gx, eyeY + gyOff - gy, cx + eyeDx + gx, eyeY + gyOff + gy, p);

        return bmp;
    }

    private static void setIdentity(float[] m) {
        m[0] = 1; m[1] = 0; m[2] = 0; m[3] = 0;
        m[4] = 0; m[5] = 1; m[6] = 0; m[7] = 0;
        m[8] = 0; m[9] = 0; m[10] = 1; m[11] = 0;
        m[12] = 0; m[13] = 0; m[14] = 0; m[15] = 1;
    }

    private static void setRotateY(float[] m, float deg) {
        double r = Math.toRadians(deg);
        float c = (float) Math.cos(r);
        float s = (float) Math.sin(r);
        m[0] = c;  m[1] = 0; m[2] = -s; m[3] = 0;
        m[4] = 0;  m[5] = 1; m[6] = 0;  m[7] = 0;
        m[8] = s;  m[9] = 0; m[10] = c; m[11] = 0;
        m[12] = 0; m[13] = 0; m[14] = 0; m[15] = 1;
    }

    private static void setRotateZ(float[] m, float deg) {
        double r = Math.toRadians(deg);
        float c = (float) Math.cos(r);
        float s = (float) Math.sin(r);
        m[0] = c;  m[1] = s;  m[2] = 0; m[3] = 0;
        m[4] = -s; m[5] = c;  m[6] = 0; m[7] = 0;
        m[8] = 0;  m[9] = 0;  m[10] = 1; m[11] = 0;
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

    private static int createProgram(String vs, String fs) {
        int v = compileShader(GLES20.GL_VERTEX_SHADER, vs);
        int f = compileShader(GLES20.GL_FRAGMENT_SHADER, fs);
        int prog = GLES20.glCreateProgram();
        GLES20.glAttachShader(prog, v);
        GLES20.glAttachShader(prog, f);
        GLES20.glLinkProgram(prog);
        int[] linked = new int[1];
        GLES20.glGetProgramiv(prog, GLES20.GL_LINK_STATUS, linked, 0);
        if (linked[0] == 0) {
            throw new RuntimeException("StarSprite link failed: " + GLES20.glGetProgramInfoLog(prog));
        }
        return prog;
    }

    private static int compileShader(int type, String source) {
        int sh = GLES20.glCreateShader(type);
        GLES20.glShaderSource(sh, source);
        GLES20.glCompileShader(sh);
        int[] ok = new int[1];
        GLES20.glGetShaderiv(sh, GLES20.GL_COMPILE_STATUS, ok, 0);
        if (ok[0] == 0) {
            throw new RuntimeException("StarSprite shader compile failed: " + GLES20.glGetShaderInfoLog(sh));
        }
        return sh;
    }
}
