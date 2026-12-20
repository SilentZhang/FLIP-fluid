package com.appdev.flipfluid;

import android.app.Activity;
import android.graphics.Color;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.os.Build;
import android.os.Bundle;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.TextView;

/**
 * Full-screen FLIP fluid simulation with two views: a flat 2D rectangle and
 * a pseudo-3D cube that can be orbited by dragging. Device tilt drives the
 * gravity vector used by the native solver in both views.
 */
public class MainActivity extends Activity implements SensorEventListener {

    private static final float GRAVITY_EARTH = 9.81f;

    private FluidSurfaceView surfaceView;
    private FluidRenderer renderer;
    private SensorManager sensorManager;
    private Sensor gyroscope;
    private Sensor accelerometer;
    private TextView statusView;
    private Button viewButton;

    // Shake-to-switch must take a deliberate burst of several hard shakes, not
    // one bump from a firm grip. Hysteresis (HIGH arms a peak, LOW re-arms)
    // keeps one continuous motion from counting as multiple peaks.
    // 2D shape cycle: blue rectangle -> ruby heart -> golden hourglass -> blue.
    private static final float SHAKE_PEAK_HIGH = 9.5f;   // m/s^2 linear accel
    private static final float SHAKE_PEAK_LOW = 4.0f;    // must drop below to re-arm
    private static final int SHAKE_PEAKS_REQUIRED = 3;   // peaks inside the window
    private static final long SHAKE_WINDOW_MS = 1200;    // window holding the peaks
    private static final long SHAKE_COOLDOWN_MS = 1500;
    private static final long SHAKE_STARTUP_GUARD_MS = 2500;
    // After a violent shake, ignore view-button taps for a short window. A
    // hand gripping and shaking the phone easily brushes the on-screen
    // toggle, which would otherwise flip 3D back to 2D unexpectedly.
    private static final long BUTTON_LOCK_MS = 1100;

    private final float[] gravityReading = new float[3];
    private volatile float roll = 0.0f;
    private long lastGyroTimeNanos = 0;
    private long lastStatusUpdate = 0;
    private long lastShakeTimeMs = 0;
    private long lastMotionTimeMs = 0;
    private int shakePeakCount = 0;
    private boolean shakePeakArmed = true;
    private long shakeWindowStartMs = 0;
    private long appStartTimeMs = System.currentTimeMillis();
    private boolean gravityInitialized = false;
    private int currentMode = 0; // 0 = blue rectangle, 1 = ruby heart, 2 = gold hourglass

    private boolean is3D = false;
    private float lastTouchX = 0f;
    private float lastTouchY = 0f;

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

        // Bottom-left: 2D / 3D view toggle.
        viewButton = new Button(this);
        viewButton.setText(getString(R.string.view_3d));
        final FrameLayout.LayoutParams viewParams = new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        viewParams.gravity = Gravity.BOTTOM | Gravity.START;
        viewParams.setMargins(dp(16), dp(16), dp(16), dp(16));
        root.addView(viewButton, viewParams);
        viewButton.setOnClickListener(v -> {
            // Only the 3D->2D direction is locked after a violent shake, so a
            // firm grip can never accidentally flip the cube back to 2D.
            // Tapping to ENTER 3D from the flat view is always accepted.
            if (is3D && System.currentTimeMillis() - lastMotionTimeMs < BUTTON_LOCK_MS) {
                return;
            }
            toggleViewMode();
        });

        // Bottom-right: reset.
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

        // 3D drag orbits the cube. In 2D the ripple is handled by
        // dispatchTouchEvent above, so ignore touches here.
        surfaceView.setOnTouchListener((v, event) -> {
            if (!is3D) return false;
            switch (event.getAction()) {
                case MotionEvent.ACTION_DOWN:
                    lastTouchX = event.getX();
                    lastTouchY = event.getY();
                    return true;
                case MotionEvent.ACTION_MOVE:
                    float dx = event.getX() - lastTouchX;
                    float dy = event.getY() - lastTouchY;
                    lastTouchX = event.getX();
                    lastTouchY = event.getY();
                    renderer.rotateView(dx, dy);
                    return true;
                case MotionEvent.ACTION_UP:
                case MotionEvent.ACTION_CANCEL:
                    return true;
                default:
                    return false;
            }
        });

        // Keep the fluid canvas edge-to-edge, but shift the overlay controls
        // into the safe area so labels and buttons are never hidden behind
        // the system status / gesture-navigation bars. On targetSdk 36 the
        // system enforces edge-to-edge, so use the modern Type-based insets
        // API (the old getSystemWindowInset* methods are deprecated) with a
        // fallback for older devices.
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            int top;
            int bottom;
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                android.graphics.Insets bars =
                        insets.getInsets(WindowInsets.Type.systemBars());
                top = bars.top;
                bottom = bars.bottom;
            } else {
                top = insets.getSystemWindowInsetTop();
                bottom = insets.getSystemWindowInsetBottom();
            }
            statusParams.topMargin = dp(16) + top;
            statusView.setLayoutParams(statusParams);
            int bottomMargin = dp(16) + bottom;
            viewParams.bottomMargin = bottomMargin;
            viewButton.setLayoutParams(viewParams);
            buttonParams.bottomMargin = bottomMargin;
            resetButton.setLayoutParams(buttonParams);
            return insets;
        });

        sensorManager = (SensorManager) getSystemService(SENSOR_SERVICE);
        if (sensorManager != null) {
            gyroscope = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE);
            accelerometer = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        }
    }

    private void toggleViewMode() {
        is3D = !is3D;
        renderer.setViewMode(is3D ? FluidRenderer.VIEW_3D : FluidRenderer.VIEW_2D);
        viewButton.setText(getString(is3D ? R.string.view_2d : R.string.view_3d));
        if (is3D) {
            // Heart and hourglass are 2D implicit shapes; force the blue
            // rectangle so the cube never contains a flattened outline.
            currentMode = 0;
            renderer.setShape(0);
        }
        updateStatus(true);
    }

    @Override
    public boolean dispatchTouchEvent(android.view.MotionEvent event) {
        // Intercept taps in the flat 2D view to spawn a ripple. Doing this at
        // the Activity level guarantees the event is seen regardless of which
        // child view the touch dispatcher targets. The event is still passed
        // on so buttons keep working.
        if (!is3D && event.getAction() == android.view.MotionEvent.ACTION_DOWN) {
            renderer.addRipple(event.getX(), event.getY(),
                    surfaceView.getWidth(), surfaceView.getHeight());
        }
        return super.dispatchTouchEvent(event);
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
            final long nowMs = System.currentTimeMillis();
            if (nowMs - appStartTimeMs < SHAKE_STARTUP_GUARD_MS) {
                return;
            }

            final float lx = event.values[0] - gravityReading[0];
            final float ly = event.values[1] - gravityReading[1];
            final float lz = event.values[2] - gravityReading[2];
            final float motion = (float) Math.sqrt(lx * lx + ly * ly + lz * lz);

            // Record strong motion in every view so the view button can lock
            // briefly and a firm grip cannot accidentally toggle the view.
            if (motion > SHAKE_PEAK_HIGH) {
                lastMotionTimeMs = nowMs;
            }

            // Shake-to-switch is a 2D-only feature. In 3D mode neither shaking
            // nor dragging may ever change the container shape or the view.
            if (is3D) return;

            // Hysteresis: a peak only counts once motion has dropped back
            // below the low threshold, so one sustained shove is one peak.
            if (motion < SHAKE_PEAK_LOW) {
                shakePeakArmed = true;
            }

            if (motion > SHAKE_PEAK_HIGH && shakePeakArmed) {
                shakePeakArmed = false;
                // A fresh burst restarts the counting window.
                if (nowMs - shakeWindowStartMs > SHAKE_WINDOW_MS) {
                    shakeWindowStartMs = nowMs;
                    shakePeakCount = 0;
                }
                shakePeakCount++;
                if (shakePeakCount >= SHAKE_PEAKS_REQUIRED
                        && nowMs - lastShakeTimeMs > SHAKE_COOLDOWN_MS) {
                    lastShakeTimeMs = nowMs;
                    shakePeakCount = 0;
                    // Blue rectangle -> ruby heart -> golden hourglass -> blue.
                    currentMode = (currentMode + 1) % 3;
                    renderer.setShape(currentMode);
                }
            }
        } else if (event.sensor.getType() == Sensor.TYPE_GYROSCOPE) {
            // The accelerometer's specific force points opposite to gravity.
            // Screen Y and the solver grid Y both point up, so -ay pulls down.
            float gx = -gravityReading[0] / GRAVITY_EARTH;
            float gy = -gravityReading[1] / GRAVITY_EARTH;

            if (is3D) {
                // True 3D: include the device Z axis so flipping the phone
                // face-up / face-down drives the liquid along the cube's depth.
                // Gyro inertia is kept small so orbiting the view does not
                // also kick the fluid around.
                float gz = -gravityReading[2] / GRAVITY_EARTH;
                final float inertia = 0.03f;
                gx += event.values[2] * inertia;         // roll about screen normal
                gy -= event.values[0] * inertia * 0.5f;  // pitch
                gz += event.values[1] * inertia * 0.5f;  // yaw -> depth slosh
                float mag = (float) Math.sqrt(gx * gx + gy * gy + gz * gz);
                if (mag > 1.5f) {
                    float s = 1.5f / mag;
                    gx *= s; gy *= s; gz *= s;
                }
                renderer.setGravity3D(gx, gy, gz);
            } else {
                // Flat 2D path (rectangle + heart + hourglass) unchanged.
                // When the phone lies flat, in-plane gravity is ~0. Fade
                // towards "down" so the liquid still settles somewhere visible.
                float planar = (float) Math.sqrt(gx * gx + gy * gy);
                if (planar < 0.15f) {
                    float t = planar / 0.15f;
                    gx = gx * t;
                    gy = gy * t - (1f - t);
                }
                final float gyroInertia = 0.10f;
                gx += event.values[2] * gyroInertia;   // rotate about screen normal
                gy -= event.values[0] * gyroInertia * 0.5f;
                float mag = (float) Math.sqrt(gx * gx + gy * gy);
                if (mag > 1.5f) {
                    gx = gx / mag * 1.5f;
                    gy = gy / mag * 1.5f;
                }
                renderer.setGravity(gx, gy);
            }

            roll = (float) Math.atan2(-gravityReading[0], gravityReading[1]);

            long now = System.currentTimeMillis();
            if (now - lastStatusUpdate > 200) {
                lastStatusUpdate = now;
                updateStatus(false);
            }
        }
    }

    private void updateStatus(boolean force) {
        int degrees = Math.round((float) Math.toDegrees(roll));
        String modeText = (currentMode == 1) ? "红宝石心形"
                : (currentMode == 2) ? "金色沙漏" : "蓝色水流";
        String viewText = is3D ? "3D 立方体" : "2D 平面";
        String gesture = is3D ? "拖动旋转" : "晃动切模式";
        statusView.setText(getString(R.string.hint) + "\n"
                + viewText + " · " + modeText + "   倾角: " + degrees + "°"
                + "\n" + gesture);
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {
        // Not used.
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }
}
