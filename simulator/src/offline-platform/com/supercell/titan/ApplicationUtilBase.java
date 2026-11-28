package com.supercell.titan;

import java.io.BufferedReader;
import java.io.FileReader;
import java.lang.reflect.Method;

/** Explicit component-only OS adapter, NOT the original APK auxiliary class.
 * Real Android system values only; no combat, animation or rendering rules.
 * The untouched original class remains in the APK and its JNI_ERR is recorded.
 */
public final class ApplicationUtilBase {
    private static Object context;
    // Component preferences are isolated from the installed game's account data.
    private static java.util.Properties preferences() throws Exception {
        java.util.Properties values = new java.util.Properties();
        java.io.File file = new java.io.File("/data/local/tmp/coc-native/component-preferences.properties");
        if (file.exists()) try (java.io.FileInputStream input = new java.io.FileInputStream(file)) {
            values.load(input);
        }
        return values;
    }
    public static synchronized String getKeyValue(String key) {
        try { return preferences().getProperty(key, ""); }
        catch (Exception e) { throw new IllegalStateException(e); }
    }
    public static synchronized void storeKeyValue(String key, String value) {
        if (key == null) return;
        try {
            java.util.Properties values = preferences();
            values.setProperty(key, value == null ? "" : value);
            try (java.io.FileOutputStream output = new java.io.FileOutputStream(
                    "/data/local/tmp/coc-native/component-preferences.properties")) {
                values.store(output, "Isolated offline component settings");
            }
        } catch (Exception e) { throw new IllegalStateException(e); }
    }
    public static void removeKeyValue(String key) {
        storeKeyValue(key, "");
    }
    public static void setKeepScreenOn(boolean enabled) {
        // ImageReader has no Activity window or display power lifecycle.
        System.err.println("OFFLINE_COMPONENT_BOUNDARY: offscreen keepScreenOn=" + enabled);
    }
    public static String getAndroidID() {
        try {
            android.content.Context ctx = (android.content.Context)systemContext();
            return android.provider.Settings.Secure.getString(ctx.getContentResolver(), "android_id");
        } catch (Exception e) { throw new IllegalStateException(e); }
    }
    public static String getPreferredLanguage() {
        return java.util.Locale.getDefault().toLanguageTag();
    }
    public static Object systemContext() throws Exception {
        if (context == null) {
            Class<?> cls = Class.forName("android.app.ActivityThread");
            Object thread = cls.getMethod("systemMain").invoke(null);
            context = cls.getMethod("getSystemContext").invoke(thread);
        }
        return context;
    }

    public static void initializeOnMainThread() throws Exception {
        Class<?> looper = Class.forName("android.os.Looper");
        if (looper.getMethod("myLooper").invoke(null) == null) looper.getMethod("prepare").invoke(null);
        systemContext();
    }

    public static int getTotalMemory() {
        try (BufferedReader r = new BufferedReader(new FileReader("/proc/meminfo"))) {
            for (String line; (line = r.readLine()) != null;) {
                if (line.startsWith("MemTotal:")) {
                    return (int)(Long.parseLong(line.trim().split("\\s+")[1]) >> 10);
                }
            }
            throw new IllegalStateException("MemTotal absent");
        } catch (Exception e) { throw new IllegalStateException(e); }
    }

    public static String getPlatformDetail(int detail) {
        try {
            if (detail == 274) return Long.toString(((long)getTotalMemory()) * 1048576L);
            if (detail != 275) throw new UnsupportedOperationException("Unadapted platform detail " + detail);
            Object ctx = systemContext();
            Class<?> contextClass = Class.forName("android.content.Context");
            Object manager = contextClass.getMethod("getSystemService", String.class).invoke(ctx, "activity");
            Class<?> infoClass = Class.forName("android.app.ActivityManager$MemoryInfo");
            Object info = infoClass.getConstructor().newInstance();
            Class.forName("android.app.ActivityManager").getMethod("getMemoryInfo", infoClass).invoke(manager, info);
            return Long.toString(infoClass.getField("availMem").getLong(info));
        } catch (Exception e) { throw new IllegalStateException(e); }
    }

    public static String getAppVersion() {
        try {
            Object ctx = systemContext();
            Object pm = Class.forName("android.content.Context").getMethod("getPackageManager").invoke(ctx);
            Object info = Class.forName("android.content.pm.PackageManager").getMethod(
                    "getPackageInfo", String.class, int.class).invoke(pm, "com.supercell.clashofclans", 0);
            return (String)Class.forName("android.content.pm.PackageInfo").getField("versionName").get(info);
        } catch (Exception e) { throw new IllegalStateException(e); }
    }
}
