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
import java.util.ArrayList;

/**
 * Self-contained 3D solid invincibility star.
 *
 * Unlike a flat textured quad (which vanishes edge-on), this is a real
 * extruded, dome-like star: a ten-point silhouette (5 tips + 5 valleys) whose
 * centre bulges out on both sides and whose rim is thinner. Front and back
 * faces carry the classic Starman artwork (golden star, two tall dark eyes
 * with white glints, no mouth); the rim sides are solid gold so the star has
 * genuine thickness when the cube is rotated to a side angle.
 *
 * The mesh lives in the cube's local space and is transformed by the caller's
 * MVP, so it rotates together with the cube. A gentle self-sway keeps it alive.
 * Depth testing is enabled only for the star's own draw so its faces occlude
 * each other correctly; it is disabled again before returning so the additive
 * fluid particles drawn afterwards still layer on top (submerged look).
 *
 * The sprite owns all its GL resources (program, VBO, texture) and is used
 * from the GL thread only, like the rest of the renderer.
 */
public class StarSprite {

    // Half-size of the star in cube-local units. Its on-screen size is then
    // derived naturally by the perspective MVP (near = larger).
    private static final float HALF_SIZE = 0.038f;

    // Solid-star profile: a flat face (so the artwork/eyes are not distorted)
    // that tapers to a sharp edge at the outline. Front and back meet at z=0
    // on the outer silhouette, so every tip converges to a point instead of a
    // column. Centre is thick; the outer ring is zero-thickness.
    private static final float FACE_DEPTH = 0.30f;   // flat face plane offset
    private static final float FACE_INNER_SCALE = 0.85f; // flat face radius
    private static final float INNER_R = 0.44f;      // star valley radius ratio

    private static final float SWAY_DEG = 16.0f;    // self-sway about local Y
    private static final float SWAY_SPEED = 1.1f;
    private static final float TILT_DEG = 7.0f;     // gentle tilt about local Z
    private static final float PULSE_AMT = 0.06f;   // breathing scale amount
    private static final float PULSE_SPEED = 2.2f;

    // Interleaved vertex: position(3) + normal(3) + uv(2) + faceFlag(1).
    // faceFlag > 0.5 = textured front/back face; 0 = solid-gold rim side.
    private static final String VERTEX_SHADER =
            "attribute vec3 aPos;\n" +
            "attribute vec3 aNormal;\n" +
            "attribute vec2 aUv;\n" +
            "attribute float aFace;\n" +
            "uniform mat4 uMVP;\n" +
            "varying vec3 vNormal;\n" +
            "varying vec2 vUv;\n" +
            "varying float vFace;\n" +
            "void main() {\n" +
            "  gl_Position = uMVP * vec4(aPos, 1.0);\n" +
            "  vNormal = aNormal;\n" +
            "  vUv = aUv;\n" +
            "  vFace = aFace;\n" +
            "}\n";

    private static final String FRAGMENT_SHADER =
            "precision mediump float;\n" +
            "uniform sampler2D uTex;\n" +
            "varying vec3 vNormal;\n" +
            "varying vec2 vUv;\n" +
            "varying float vFace;\n" +
            "void main() {\n" +
            "  vec3 N = normalize(vNormal);\n" +
            "  vec3 L = normalize(vec3(0.35, 0.6, 0.85));\n" +
            "  float diff = max(dot(N, L), 0.0);\n" +
            "  float amb = 0.72;\n" +
            "  if (vFace > 0.5) {\n" +
            "    vec4 c = texture2D(uTex, vUv);\n" +
            "    if (c.a < 0.02) discard;\n" +
            "    gl_FragColor = vec4(c.rgb * (amb + 0.40 * diff), c.a);\n" +
            "  } else {\n" +
            "    vec3 gold = vec3(1.0, 0.80, 0.22);\n" +
            "    vec3 bright = vec3(1.0, 0.94, 0.55);\n" +
            "    float spec = pow(max(dot(N, normalize(L + vec3(0.0, 0.0, 1.0))), 0.0), 18.0);\n" +
            "    gl_FragColor = vec4(gold * (amb + 0.35 * diff) + bright * spec * 0.55, 1.0);\n" +
            "  }\n" +
            "}\n";

    // Slightly larger than the silhouette so the textured face covers the
    // whole artwork without sampling outside the transparent bitmap.
    private static final float UV_REACH = 0.46f;

    private static final float[] STAR_MESH = buildStarSolid();
    private static final int VERTEX_COUNT = STAR_MESH.length / 9;

    private final FloatBuffer meshBuffer;

    private int program = 0;
    private int aPos = -1, aNormal = -1, aUv = -1, aFace = -1;
    private int uMVP = -1;
    private int uTex = -1;
    private int vbo = 0;
    private int texture = 0;

    public StarSprite() {
        ByteBuffer bb = ByteBuffer.allocateDirect(STAR_MESH.length * 4);
        bb.order(ByteOrder.nativeOrder());
        meshBuffer = bb.asFloatBuffer();
        meshBuffer.put(STAR_MESH);
        meshBuffer.position(0);
    }

    /**
     * Forget GL handles that belong to a previous EGL context. When the
     * GLSurfaceView context is recreated (Activity restart, app restored from
     * background, coverage install, EGL context loss) the old object names are
     * invalid in the new context and may even alias freshly generated buffers.
     * Clearing the Java-side handles without calling glDelete lets {@link #create()}
     * rebuild everything against the current context. Safe to call any time.
     */
    public void reset() {
        program = 0;
        aPos = -1; aNormal = -1; aUv = -1; aFace = -1;
        uMVP = -1; uTex = -1;
        vbo = 0;
        texture = 0;
    }

    /** Create GL resources. Must be called on the GL thread with a valid context. */
    public void create() {
        if (program != 0) return;
        program = createProgram(VERTEX_SHADER, FRAGMENT_SHADER);
        aPos = GLES20.glGetAttribLocation(program, "aPos");
        aNormal = GLES20.glGetAttribLocation(program, "aNormal");
        aUv = GLES20.glGetAttribLocation(program, "aUv");
        aFace = GLES20.glGetAttribLocation(program, "aFace");
        uMVP = GLES20.glGetUniformLocation(program, "uMVP");
        uTex = GLES20.glGetUniformLocation(program, "uTex");

        int[] b = new int[1];
        GLES20.glGenBuffers(1, b, 0);
        vbo = b[0];
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vbo);
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, STAR_MESH.length * 4,
                meshBuffer, GLES20.GL_STATIC_DRAW);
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
     * Draw the solid star as a cube-local 3D object. Depth testing is turned
     * on just for this call so front/back/side faces occlude correctly, then
     * turned off so subsequent additive particles layer on top (submerged).
     *
     * @param mvp    column-major model-view-projection of the cube space
     * @param worldY local-space Y of the star centre inside the cube
     * @param aspect unused (kept for API compatibility)
     * @param now    current time in nanoseconds (drives the self-sway)
     */
    public void draw(float[] mvp, float worldY, float aspect, long now) {
        if (program == 0) return;
        final float t = now / 1_000_000_000.0f;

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
        final int stride = 9 * 4;
        GLES20.glEnableVertexAttribArray(aPos);
        GLES20.glVertexAttribPointer(aPos, 3, GLES20.GL_FLOAT, false, stride, 0);
        GLES20.glEnableVertexAttribArray(aNormal);
        GLES20.glVertexAttribPointer(aNormal, 3, GLES20.GL_FLOAT, false, stride, 12);
        GLES20.glEnableVertexAttribArray(aUv);
        GLES20.glVertexAttribPointer(aUv, 2, GLES20.GL_FLOAT, false, stride, 24);
        GLES20.glEnableVertexAttribArray(aFace);
        GLES20.glVertexAttribPointer(aFace, 1, GLES20.GL_FLOAT, false, stride, 32);

        // Correct self-occlusion for a solid, then restore the renderer's
        // depth-off state so the fluid drawn next still blends over the star.
        GLES20.glEnable(GLES20.GL_DEPTH_TEST);
        GLES20.glDepthFunc(GLES20.GL_LEQUAL);
        GLES20.glDepthMask(true);
        GLES20.glClear(GLES20.GL_DEPTH_BUFFER_BIT);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, VERTEX_COUNT);
        GLES20.glDisable(GLES20.GL_DEPTH_TEST);

        GLES20.glDisableVertexAttribArray(aPos);
        GLES20.glDisableVertexAttribArray(aNormal);
        GLES20.glDisableVertexAttribArray(aUv);
        GLES20.glDisableVertexAttribArray(aFace);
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

    /**
     * Builds a solid star whose face is flat (artwork undistorted) and whose
     * edges bevel to a sharp outline at z=0. Front and back share that outline,
     * so each of the five tips converges to a single point -- no column-like
     * side walls. Structure per side: a flat inner face (fan) plus a tapered
     * bevel from the inner ring to the zero-thickness outer silhouette.
     */
    private static float[] buildStarSolid() {
        final int N = 10;
        float[] ox = new float[N];
        float[] oy = new float[N];
        for (int i = 0; i < N; i++) {
            double a = Math.toRadians(90.0 + i * 36.0);
            float r = (i % 2 == 0) ? 1.0f : INNER_R;
            ox[i] = (float) (Math.cos(a) * r);
            oy[i] = (float) (Math.sin(a) * r);
        }

        ArrayList<Float> v = new ArrayList<>();

        // ---- FRONT (z = +FACE_DEPTH) ----
        // Flat face fan: centre + inner ring. UVs sample the artwork so the
        // eyes stay upright and undistorted on this flat plane.
        for (int i = 0; i < N; i++) {
            int j = (i + 1) % N;
            float[] p0 = {0f, 0f, FACE_DEPTH};
            float[] p1 = {ox[i] * FACE_INNER_SCALE, oy[i] * FACE_INNER_SCALE, FACE_DEPTH};
            float[] p2 = {ox[j] * FACE_INNER_SCALE, oy[j] * FACE_INNER_SCALE, FACE_DEPTH};
            float[] u0 = {0.5f, 0.5f};
            float[] u1 = {0.5f + ox[i] * UV_REACH * FACE_INNER_SCALE,
                          0.5f - oy[i] * UV_REACH * FACE_INNER_SCALE};
            float[] u2 = {0.5f + ox[j] * UV_REACH * FACE_INNER_SCALE,
                          0.5f - oy[j] * UV_REACH * FACE_INNER_SCALE};
            pushTri(v, p0, p1, p2, u0, u1, u2, 1f, null);
        }
        // Front bevel: inner ring -> outer silhouette at z=0. Solid gold,
        // tapering so tips converge to a point.
        for (int i = 0; i < N; i++) {
            int j = (i + 1) % N;
            float[] p0 = {ox[i] * FACE_INNER_SCALE, oy[i] * FACE_INNER_SCALE, FACE_DEPTH};
            float[] p1 = {ox[j] * FACE_INNER_SCALE, oy[j] * FACE_INNER_SCALE, FACE_DEPTH};
            float[] p2 = {ox[j], oy[j], 0f};
            float[] p3 = {ox[i], oy[i], 0f};
            pushTri(v, p0, p1, p2, null, null, null, 0f, null);
            pushTri(v, p0, p2, p3, null, null, null, 0f, null);
        }

        // ---- BACK (z = -FACE_DEPTH) ----
        for (int i = 0; i < N; i++) {
            int j = (i + 1) % N;
            float[] p0 = {0f, 0f, -FACE_DEPTH};
            float[] p1 = {ox[j] * FACE_INNER_SCALE, oy[j] * FACE_INNER_SCALE, -FACE_DEPTH};
            float[] p2 = {ox[i] * FACE_INNER_SCALE, oy[i] * FACE_INNER_SCALE, -FACE_DEPTH};
            float[] u0 = {0.5f, 0.5f};
            float[] u1 = {0.5f - ox[j] * UV_REACH * FACE_INNER_SCALE,
                          0.5f - oy[j] * UV_REACH * FACE_INNER_SCALE};
            float[] u2 = {0.5f - ox[i] * UV_REACH * FACE_INNER_SCALE,
                          0.5f - oy[i] * UV_REACH * FACE_INNER_SCALE};
            pushTri(v, p0, p1, p2, u0, u1, u2, 1f, null);
        }
        for (int i = 0; i < N; i++) {
            int j = (i + 1) % N;
            float[] p0 = {ox[j] * FACE_INNER_SCALE, oy[j] * FACE_INNER_SCALE, -FACE_DEPTH};
            float[] p1 = {ox[i] * FACE_INNER_SCALE, oy[i] * FACE_INNER_SCALE, -FACE_DEPTH};
            float[] p2 = {ox[i], oy[i], 0f};
            float[] p3 = {ox[j], oy[j], 0f};
            pushTri(v, p0, p1, p2, null, null, null, 0f, null);
            pushTri(v, p0, p2, p3, null, null, null, 0f, null);
        }

        float[] out = new float[v.size()];
        for (int i = 0; i < v.size(); i++) out[i] = v.get(i);
        return out;
    }

    /** Push one flat-shaded triangle. If normalOverride is set, use it. */
    private static void pushTri(ArrayList<Float> v,
                                float[] p0, float[] p1, float[] p2,
                                float[] u0, float[] u1, float[] u2,
                                float face, float[] normalOverride) {
        float nx, ny, nz;
        if (normalOverride != null) {
            nx = normalOverride[0]; ny = normalOverride[1]; nz = normalOverride[2];
        } else {
            float e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
            float e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
            nx = e1y * e2z - e1z * e2y;
            ny = e1z * e2x - e1x * e2z;
            nz = e1x * e2y - e1y * e2x;
            float len = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
            if (len < 1e-6f) { nx = 0f; ny = 0f; nz = 1f; }
            else { nx /= len; ny /= len; nz /= len; }
        }
        float[] du = {0.5f, 0.5f};
        pushVertex(v, p0, nx, ny, nz, u0 != null ? u0 : du, face);
        pushVertex(v, p1, nx, ny, nz, u1 != null ? u1 : du, face);
        pushVertex(v, p2, nx, ny, nz, u2 != null ? u2 : du, face);
    }

    private static void pushVertex(ArrayList<Float> v, float[] p,
                                   float nx, float ny, float nz,
                                   float[] uv, float face) {
        v.add(p[0]); v.add(p[1]); v.add(p[2]);
        v.add(nx); v.add(ny); v.add(nz);
        v.add(uv[0]); v.add(uv[1]);
        v.add(face);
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
        float inner = outer * 0.44f;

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

        RadialGradient g = new RadialGradient(
                cx - outer * 0.18f, cy - outer * 0.22f, outer * 1.15f,
                new int[]{0xFFFFF6B0, 0xFFFFD23A, 0xFFFFB300, 0xFFF08C00},
                new float[]{0f, 0.35f, 0.72f, 1f},
                Shader.TileMode.CLAMP);
        p.setShader(g);
        c.drawPath(star, p);
        p.setShader(null);

        float eyeY = cy - S * 0.02f;
        float eyeDx = S * 0.115f;
        float eyeRx = S * 0.050f;
        float eyeRy = S * 0.135f;
        p.setColor(0xFF1B0E02);
        c.drawOval(cx - eyeDx - eyeRx, eyeY - eyeRy, cx - eyeDx + eyeRx, eyeY + eyeRy, p);
        c.drawOval(cx + eyeDx - eyeRx, eyeY - eyeRy, cx + eyeDx + eyeRx, eyeY + eyeRy, p);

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
