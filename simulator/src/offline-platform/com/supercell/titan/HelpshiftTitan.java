package com.supercell.titan;

/** Explicit unavailable customer-support boundary; no SDK, network or game rules. */
public final class HelpshiftTitan {
    private static void unavailable(String operation) {
        System.err.println("OFFLINE_COMPONENT_BOUNDARY: Helpshift unavailable: " + operation);
    }
    public static void start(String a, String b, String c, int d) { unavailable("start"); }
    public static void setMetadata(String key, String value) { unavailable("metadata"); }
    public static void setMetadataCallback() { unavailable("metadataCallback"); }
    public static void setMetadataTags(String tags) { unavailable("metadataTags"); }
    public static void setCustomIssueField(String a, String b, String c) { unavailable("customIssue"); }
    public static void setInternalCustomIssueField(String a, String b, String c) { unavailable("internalIssue"); }
    public static void setSDKLanguage(String language) { unavailable("language"); }
    public static void setContactUsMode(int mode) { unavailable("contactMode"); }
    public static void setEnableFullPrivacy(boolean enabled) { unavailable("privacy"); }
    public static void login(String a, String b, String c, String d) { unavailable("login"); }
    public static void leaveBreadcrumb(String message) { unavailable("breadcrumb"); }
    public static void clearMetadata() { unavailable("clearMetadata"); }
    public static void setInitialUserMessage(String message) { unavailable("initialMessage"); }
    public static void setWithTagsMatching(String tags) { unavailable("matchingTags"); }
    public static void setPushNotificationToken(String token) { unavailable("pushToken"); }
    public static void requestNotificationCount() { unavailable("notificationCount"); }
    public static void onResume() { unavailable("resume"); }
    public static void enableChat() { unavailable("chat"); }
    public static int getNotificationCount() { return 0; }
    public static boolean isVisible() { return false; }
}
