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
 * Self-contained 2D billboard sprite of the classic Mario invincibility star.
 *
 * The star artwork is drawn once into a Bitmap with Canvas (yellow five-point
 * star, two tall dark eyes with white glints, no mouth) and uploaded as an
 * OpenGL texture. Each frame the sprite is drawn as a camera-facing quad whose
 * centre is projected from a world-space point through the caller's MVP, so it
 * tracks the liquid surface inside the 3D cube. A gentle sway + breathing
 * scale animation lives entirely inside this class.
 *
 * The sprite owns all of its GL resources (program, VBO, texture) and is safe
 * to use from the GL thread only, like the rest of the renderer.
 */
public class StarSprite {

    // World-space half-height of the star at the cube's local space. The
    // projected NDC size is derived from this so it scales with camera depth.
    private static final float WORLD_HALF = 0.038f;

    private static final float SWAY_DEG = 16.0f;    // max sway angle
    private static final float SWAY_SPEED = 1.3f;   // rad/s of sway phase
    private static final float PULSE_AMT = 0.07f;   // breathing scale amount
    private static final float PULSE_SPEED = 2.4f;

    private static final String VERTEX_SHADER =
            "attribute vec2 aCorner;\n" +
            "uniform vec2 uCenter;\n" +
            "uniform float uHalf;\n" +
            "uniform float uAspect;\n" +
            "uniform float uAngle;\n" +
            "uniform float uPulse;\n" +
            "varying vec2 vTex;\n" +
            "void main() {\n" +
            "  vec2 p = aCorner * uHalf * uPulse;\n" +
            // Make x/y units visually equal, then rotate in that square space.
            "  p.x /= uAspect;\n" +
            "  float c = cos(uAngle);\n" +
            "  float s = sin(uAngle);\n" +
            "  vec2 r = vec2(c * p.x - s * p.y, s * p.x + c * p.y);\n" +
            "  gl_Position = vec4(uCenter + r, 0.0, 1.0);\n" +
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

    // Fullscreen-quad corners in [-1,1], triangle strip order.
    private static final float[] QUAD = {
            -1f, -1f,
             1f, -1f,
            -1f,  1f,
             1f,  1f
    };

    private final FloatBuffer quadBuffer;

    private int program = 0;
    private int aCorner = -1;
    private int uCenter = -1, uHalf = -1, uAspect = -1, uAngle = -1, uPulse = -1, uTex = -1;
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
        uCenter = GLES20.glGetUniformLocation(program, "uCenter");
        uHalf = GLES20.glGetUniformLocation(program, "uHalf");
        uAspect = GLES20.glGetUniformLocation(program, "uAspect");
        uAngle = GLES20.glGetUniformLocation(program, "uAngle");
        uPulse = GLES20.glGetUniformLocation(program, "uPulse");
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
     * Draw the billboard star. Called before the additive fluid particles so
     * the liquid blends over it and it reads as submerged.
     *
     * @param mvp    column-major model-view-projection of the cube space
     * @param worldY local-space Y of the star centre inside the cube
     * @param aspect viewport width / height
     * @param now    current time in nanoseconds (drives the animation)
     */
    public void draw(float[] mvp, float worldY, float aspect, long now) {
        if (program == 0) return;
        final float t = now / 1_000_000_000.0f;

        // Project centre and a point one half-height above it into NDC.
        float[] c = projectNdc(mvp, 0f, worldY, 0f);
        float[] up = projectNdc(mvp, 0f, worldY + WORLD_HALF, 0f);
        float half = Math.abs(up[1] - c[1]);
        if (half < 0.012f) half = 0.012f;
        if (half > 0.30f) half = 0.30f;

        float angle = (float) Math.toRadians(SWAY_DEG * (float) Math.sin(t * SWAY_SPEED));
        float pulse = 1.0f + PULSE_AMT * (float) Math.sin(t * PULSE_SPEED);

        GLES20.glUseProgram(program);
        GLES20.glUniform2f(uCenter, c[0], c[1]);
        GLES20.glUniform1f(uHalf, half);
        GLES20.glUniform1f(uAspect, aspect);
        GLES20.glUniform1f(uAngle, angle);
        GLES20.glUniform1f(uPulse, pulse);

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

    /** Project a local point through a column-major MVP into NDC (x, y). */
    private static float[] projectNdc(float[] m, float x, float y, float z) {
        float cx = m[0] * x + m[4] * y + m[8] * z + m[12];
        float cy = m[1] * x + m[5] * y + m[9] * z + m[13];
        float cw = m[3] * x + m[7] * y + m[11] * z + m[15];
        if (cw < 0.0001f) cw = 0.0001f;
        return new float[]{cx / cw, cy / cw};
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
