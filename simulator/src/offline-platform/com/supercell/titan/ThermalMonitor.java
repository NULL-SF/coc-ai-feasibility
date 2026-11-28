package com.supercell.titan;

import android.content.Context;
import java.util.HashMap;
import java.util.Map;

/** Component-only OS telemetry adapter, NOT the original APK auxiliary class.
 * Native home initialization uses this JNI interface for performance sessions.
 * Session bookkeeping follows thermal-dex-evidence.json; temperatures/statuses
 * come from Android PowerManager. No village/combat/editor functions live here.
 * This offscreen component has no Activity lifecycle or thermal prediction job.
 */
public final class ThermalMonitor {
    private static final ThermalMonitor INSTANCE = new ThermalMonitor();
    private final Map<String, Session> sessions = new HashMap<String, Session>();
    public static ThermalMonitor getInstance() { return INSTANCE; }
    public static boolean isThermalStatusAvailable() { return android.os.Build.VERSION.SDK_INT >= 29; }
    public static int getCurrentThermalStatus(Context context) {
        if (!isThermalStatusAvailable()) return -1;
        try {
            Object manager = context.getSystemService("power");
            if (manager == null) return 0; // Original DEX null-service branch.
            return ((Integer) Class.forName("android.os.PowerManager")
                .getMethod("getCurrentThermalStatus").invoke(manager)).intValue();
        } catch (Exception error) { throw new IllegalStateException("Android thermal query failed", error); }
    }
    private static final class Session {
        int minStatus, maxStatus, statusAtStart;
        boolean paused;
        Session(Context context) {
            minStatus = maxStatus = statusAtStart = getCurrentThermalStatus(context);
        }
    }
    public static final class SessionResult {
        public int minStatus, maxStatus, statusAtStart, statusAtEnd;
        public boolean success;
    }
    public synchronized void startSession(Context context, String name) {
        if (!sessions.containsKey(name)) sessions.put(name, new Session(context));
    }
    public synchronized void pauseSession(Context context, String name) {
        Session session = sessions.get(name); if (session != null) session.paused = true;
    }
    public synchronized void resumeSession(Context context, String name) {
        Session session = sessions.get(name); if (session != null) session.paused = false;
    }
    public synchronized SessionResult endSession(Context context, String name) {
        SessionResult result = new SessionResult(); Session session = sessions.remove(name);
        if (session != null) {
            result.success = true; result.minStatus = session.minStatus;
            result.maxStatus = session.maxStatus; result.statusAtStart = session.statusAtStart;
            result.statusAtEnd = getCurrentThermalStatus(context);
        }
        return result;
    }
}
