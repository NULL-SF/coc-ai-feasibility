/** An offline component host: genuine ART VM, no account or network code. */
public final class OfflineBattleHost {
    public static byte[] encodeImage(int[] colors, int width, int height, int quality) {
        android.graphics.Bitmap image = android.graphics.Bitmap.createBitmap(colors, width, height, android.graphics.Bitmap.Config.ARGB_8888);
        try {
            java.io.ByteArrayOutputStream output = new java.io.ByteArrayOutputStream();
            if (!image.compress(android.graphics.Bitmap.CompressFormat.JPEG, quality, output))
                throw new IllegalStateException("Android JPEG encoding failed");
            return output.toByteArray();
        } finally { image.recycle(); }
    }
    public static boolean isPlayingUserMusic() throws Exception {
        Object context = com.supercell.titan.ApplicationUtilBase.systemContext();
        Object manager = Class.forName("android.content.Context")
            .getMethod("getSystemService", String.class).invoke(context, "audio");
        if (manager == null) throw new IllegalStateException("Android audio service unavailable");
        return (Boolean) Class.forName("android.media.AudioManager")
            .getMethod("isMusicActive").invoke(manager);
    }
    private static native void start(String path, Object context);
    public static void main(String[] args) throws Exception {
        System.load("/data/local/tmp/coc-native/liboffline_art_host.so");
        com.supercell.titan.ApplicationUtilBase.initializeOnMainThread();
        start("/data/local/tmp/coc-native/lib/libg.so", com.supercell.titan.ApplicationUtilBase.systemContext());
    }
}
