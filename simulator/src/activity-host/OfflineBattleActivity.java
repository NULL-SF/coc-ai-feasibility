package research.coc.offline;

/** Real Android Activity lifecycle for an isolated offline component probe. */
public final class OfflineBattleActivity extends android.app.Activity {
    @Override public void onCreate(android.os.Bundle state) {
        super.onCreate(state);
        android.widget.TextView text = new android.widget.TextView(this);
        text.setText("Offline original-engine component research host");
        setContentView(text);
        try {
            java.lang.reflect.Field context = com.supercell.titan.ApplicationUtilBase.class.getDeclaredField("context");
            context.setAccessible(true);
            context.set(null, this);
            java.io.FileOutputStream log = new java.io.FileOutputStream(new java.io.File(getFilesDir(), "host.log"));
            Class.forName("android.system.Os").getMethod("dup2", java.io.FileDescriptor.class, int.class).invoke(null, log.getFD(), 1);
            Class.forName("android.system.Os").getMethod("dup2", java.io.FileDescriptor.class, int.class).invoke(null, log.getFD(), 2);
            System.loadLibrary("offline_art_host");
            final String path = getApplicationInfo().nativeLibraryDir + "/libg.so";
            new Thread(() -> {
                try {
                    Class<?> host = Class.forName("OfflineBattleHost");
                    java.lang.reflect.Method start = host.getDeclaredMethod("start", String.class, Object.class);
                    start.setAccessible(true);
                    start.invoke(null, path, this);
                } catch (Throwable error) { error.printStackTrace(); }
            }, "offline-native-host").start();
        } catch (Throwable error) { error.printStackTrace(); text.setText(error.toString()); }
    }
}
