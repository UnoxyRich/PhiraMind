package org.phiramind.touchcheck;

import android.app.Activity;
import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.os.Bundle;
import android.os.SystemClock;
import android.view.MotionEvent;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;

/** A dedicated test surface. Only events inside this activity are visible here. */
public final class Receiver extends Activity {
    private FileOutputStream out;
    private long origin = -1;
    private Surface screen;

    private static final class Surface extends View {
        final Paint pen = new Paint(Paint.ANTI_ALIAS_FLAG);
        final float[] x = new float[32], y = new float[32];
        int count;

        Surface(Context context) {
            super(context);
        }

        void update(MotionEvent e) {
            int phase = e.getActionMasked();
            count = 0;
            if (phase != MotionEvent.ACTION_CANCEL && phase != MotionEvent.ACTION_UP) {
                for (int i = 0; i < e.getPointerCount(); i++) {
                    if (phase == MotionEvent.ACTION_POINTER_UP && e.getActionIndex() == i) continue;
                    x[count] = e.getX(i);
                    y[count++] = e.getY(i);
                }
            }
            invalidate();
        }

        @Override protected void onDraw(Canvas canvas) {
            canvas.drawColor(0xff172443);
            pen.setColor(0xff8c74ff);
            // Keep the screen stream active between contacts, even on a long rest.
            float tick = (SystemClock.uptimeMillis() % 5000) * getWidth() / 5000f;
            canvas.drawRect(0, 0, tick, 4, pen);
            pen.setColor(0xff65e8bf);
            for (int i = 0; i < count; i++) canvas.drawCircle(x[i], y[i], 18, pen);
            postInvalidateDelayed(200);
        }
    }

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        screen = new Surface(this);
        setContentView(screen);
        getWindow().setDecorFitsSystemWindows(false);
        try {
            out = openFileOutput("events.jsonl", MODE_PRIVATE);
        } catch (IOException failure) {
            throw new IllegalStateException(failure);
        }
    }

    @Override public void onWindowFocusChanged(boolean focused) {
        super.onWindowFocusChanged(focused);
        if (focused) {
            WindowInsetsController ui = getWindow().getInsetsController();
            ui.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
            ui.hide(WindowInsets.Type.systemBars());
        }
    }

    @Override public boolean dispatchTouchEvent(MotionEvent event) {
        screen.update(event);
        StringBuilder lines = new StringBuilder();
        // Android may batch several MOVE samples into one callback.
        for (int i = 0; i < event.getHistorySize(); i++) append(lines, event, i);
        append(lines, event, -1);
        try {
            out.write(lines.toString().getBytes(StandardCharsets.US_ASCII));
        } catch (IOException failure) {
            throw new IllegalStateException(failure);
        }
        return true;
    }

    private void append(StringBuilder text, MotionEvent e, int history) {
        boolean past = history >= 0;
        long time = past ? e.getHistoricalEventTime(history) : e.getEventTime();
        if (origin < 0) origin = time;
        text.append('[').append(time - origin)
            .append(',').append(past ? MotionEvent.ACTION_MOVE : e.getActionMasked())
            .append(',').append(past ? 0 : e.getActionIndex())
            .append(',').append(past)
            .append(',').append(e.getSource());
        for (int p = 0; p < e.getPointerCount(); p++) {
            text.append(",[").append(e.getPointerId(p))
                .append(',').append(past ? e.getHistoricalX(p, history) : e.getX(p))
                .append(',').append(past ? e.getHistoricalY(p, history) : e.getY(p))
                .append(',').append(past ? e.getHistoricalPressure(p, history) : e.getPressure(p))
                .append(',').append(e.getToolType(p)).append(']');
        }
        text.append("]\n");
    }

    @Override public void onDestroy() {
        try {
            if (out != null) out.close();
        } catch (IOException failure) {
            throw new IllegalStateException(failure);
        }
        super.onDestroy();
    }
}
