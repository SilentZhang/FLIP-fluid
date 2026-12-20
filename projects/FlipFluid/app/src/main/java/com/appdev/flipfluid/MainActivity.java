package com.appdev.flipfluid;

import android.app.Activity;
import android.graphics.Color;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.os.Bundle;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.TextView;

/**
 * Full-screen FLIP fluid simulation. Device tilt (gyroscope, stabilised by the
 * accelerometer) rotates the gravity vector used by the native solver.
 */
public class MainActivity extends Activity implements SensorEventListener {

    private static final float GRAVITY_EARTH = 9.81f;

    private FluidSurfaceView surfaceView;
    private FluidRenderer renderer;
    private SensorManager sensorManager;
    private Sensor gyroscope;
    private Sensor accelerometer;
    private TextView statusView;

    private static final float SHAKE_THRESHOLD = 6.5f;   // m/s^2 of linear accel
    private static final long SHAKE_COOLDOWN_MS = 1500;
    private static final long SHAKE_STARTUP_GUARD_MS = 2500;

    private final float[] gravityReading = new float[3];
    private volatile float roll = 0.0f;
    private long lastGyroTimeNanos = 0;
    private long lastStatusUpdate = 0;
    private long lastShakeTimeMs = 0;
    private long appStartTimeMs = System.currentTimeMillis();
    private boolean gravityInitialized = false;
    private int currentMode = 0; // 0 = blue rectangle, 1 = ruby heart

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        renderer = new FluidRenderer();
        surfaceView = new FluidSurfaceView(this, renderer);

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.rgb(8, 10, 24));
        root.addView(surfaceView, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT));

        statusView = new TextView(this);
        statusView.setTextColor(Color.WHITE);
        statusView.setTextSize(14f);
        statusView.setShadowLayer(3f, 1f, 1f, Color.BLACK);
        statusView.setText(getString(R.string.hint));
        final FrameLayout.LayoutParams statusParams = new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        statusParams.gravity = Gravity.TOP | Gravity.START;
        statusParams.setMargins(dp(16), dp(16), dp(16), dp(16));
        root.addView(statusView, statusParams);

        Button resetButton = new Button(this);
        resetButton.setText(getString(R.string.reset));
        final FrameLayout.LayoutParams buttonParams = new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        buttonParams.gravity = Gravity.BOTTOM | Gravity.END;
        buttonParams.setMargins(dp(16), dp(16), dp(16), dp(16));
        root.addView(resetButton, buttonParams);
        resetButton.setOnClickListener(v -> renderer.reset());

        setContentView(root);

        // Keep the fluid canvas edge-to-edge, but shift the overlay controls
        // into the safe area so the status text and reset button are never
        // hidden behind the system status / gesture-navigation bars.
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            statusParams.topMargin = dp(16) + insets.getSystemWindowInsetTop();
            statusView.setLayoutParams(statusParams);
            buttonParams.bottomMargin = dp(16) + insets.getSystemWindowInsetBottom();
            resetButton.setLayoutParams(buttonParams);
            return insets;
        });

        sensorManager = (SensorManager) getSystemService(SENSOR_SERVICE);
        if (sensorManager != null) {
            gyroscope = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE);
            accelerometer = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        surfaceView.onResume();
        if (sensorManager != null) {
            if (accelerometer != null) {
                sensorManager.registerListener(
                        this, accelerometer, SensorManager.SENSOR_DELAY_GAME);
            }
            if (gyroscope != null) {
                sensorManager.registerListener(
                        this, gyroscope, SensorManager.SENSOR_DELAY_GAME);
            }
        }
    }

    @Override
    protected void onPause() {
        if (sensorManager != null) {
            sensorManager.unregisterListener(this);
        }
        surfaceView.onPause();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        renderer.release();
        super.onDestroy();
    }

    @Override
    public void onSensorChanged(SensorEvent event) {
        if (event.sensor.getType() == Sensor.TYPE_ACCELEROMETER) {
            // Low-pass filter: keep the gravity component, remove linear motion.
            final float alpha = 0.12f;
            if (!gravityInitialized) {
                // First sample: seed the low-pass filter so the initial jump
                // from 0 to ~9.8 m/s^2 is not mistaken for a shake.
                gravityReading[0] = event.values[0];
                gravityReading[1] = event.values[1];
                gravityReading[2] = event.values[2];
                gravityInitialized = true;
                return;
            }
            gravityReading[0] = alpha * event.values[0] + (1 - alpha) * gravityReading[0];
            gravityReading[1] = alpha * event.values[1] + (1 - alpha) * gravityReading[1];
            gravityReading[2] = alpha * event.values[2] + (1 - alpha) * gravityReading[2];

            // Ignore shakes during startup while the filter settles.
            if (System.currentTimeMillis() - appStartTimeMs < SHAKE_STARTUP_GUARD_MS) {
                return;
            }

            // Detect a vigorous shake: linear acceleration (raw minus the
            // slowly-filtered gravity) above a threshold toggles the mode.
            // Cooldown prevents a single shake from flipping many times.
            final float lx = event.values[0] - gravityReading[0];
            final float ly = event.values[1] - gravityReading[1];
            final float lz = event.values[2] - gravityReading[2];
            final float motion = (float) Math.sqrt(lx * lx + ly * ly + lz * lz);
            final long nowMs = System.currentTimeMillis();
            if (motion > SHAKE_THRESHOLD && nowMs - lastShakeTimeMs > SHAKE_COOLDOWN_MS) {
                lastShakeTimeMs = nowMs;
                currentMode = (currentMode == 0) ? 1 : 0;
                renderer.setShape(currentMode);
            }
        } else if (event.sensor.getType() == Sensor.TYPE_GYROSCOPE) {
            // The accelerometer's specific force points opposite to gravity.
            // Project gravity onto the screen plane (X/Y). Screen Y and the
            // solver grid Y both point up, so -ay means gravity pulls down.
            // Using the accelerometer directly is stable; integrating the
            // gyroscope alone drifts badly (it sent the fluid to the ceiling).
            float gx = -gravityReading[0] / GRAVITY_EARTH;
            float gy = -gravityReading[1] / GRAVITY_EARTH;

            // When the phone lies flat, in-plane gravity is ~0. Fade towards
            // "down" so the liquid still settles somewhere visible.
            float planar = (float) Math.sqrt(gx * gx + gy * gy);
            if (planar < 0.15f) {
                float t = planar / 0.15f;
                gx = gx * t;
                gy = gy * t - (1f - t);
            }

            // Gyroscope adds dynamic inertia: flicking/rotating the phone
            // sloshes the fluid sideways. This is the gyroscope's contribution.
            gx += event.values[2] * 0.10f;   // rotate about screen normal -> sideways
            gy -= event.values[0] * 0.05f;   // rotate about X -> fore/aft

            // Clamp so a hard shake cannot blow up the solver.
            float mag = (float) Math.sqrt(gx * gx + gy * gy);
            if (mag > 1.5f) {
                gx = gx / mag * 1.5f;
                gy = gy / mag * 1.5f;
            }

            renderer.setGravity(gx, gy);

            // Tilt readout from the accelerometer is stable and does not drift.
            roll = (float) Math.atan2(-gravityReading[0], gravityReading[1]);

            long now = System.currentTimeMillis();
            if (now - lastStatusUpdate > 200) {
                lastStatusUpdate = now;
                int degrees = Math.round((float) Math.toDegrees(roll));
                String modeText = (currentMode == 1) ? "模式: 红宝石心形" : "模式: 蓝色水流";
                statusView.setText(getString(R.string.hint) + "\n" + modeText
                        + "   倾角: " + degrees + "°");
            }
        }
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {
        // Not used.
    }

    private static float wrapAngle(float angle) {
        while (angle > Math.PI) angle -= 2 * Math.PI;
        while (angle < -Math.PI) angle += 2 * Math.PI;
        return angle;
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }
}
