package com.supercell.titan.zendesk;
import android.content.Context;

/** Explicit unavailable-service adapter for the isolated offline component.
 * Reports failure to the original native SDK state machine, never success.
 * No support session or external application/network interaction is performed.
 */
public final class ZendeskKt {
    public static void initializeMessagingSdk(Context context, String configuration,
                                             IMessagingSdkInitCallback callback) {
        System.err.println("OFFLINE_COMPONENT_BOUNDARY: Zendesk unavailable; onFailure");
        callback.onFailure();
    }
}
