# Native placement feedback — 2026-11-13

The isolated combat host omitted presentation updates normally called by the
complete application loop. Error text was posted by native `0x896b70` into the
HUD message owner, but its `0x8b98e0` expiry/fade update never ran. Scene deployment
indicator state was set by native input but lacked `0x8f3910` animation and
`0x77aee0` border presentation updates.

`original_deployment_feedback.py` invokes those unchanged native functions.
`Battle.image` advances their wall clock; a bounded 20 Hz paused presentation
pump publishes frames while native feedback remains active. It does not poll
world input, execute commands, advance logic, or append/drop observations. Existing
feedback is aged before input dispatch, preventing a long idle interval from
expiring a newly created message immediately. Resident teardown uses native
`0x8b9720` and the native expiry update to dispose of old text.

The deployment mask and border geometry remain native `0x77c760`, constructed
from native tile occupancy and rendered through the original mask/outline passes
and `stage_indicator` shader. No browser border or custom placement mask was
added. At the widest camera view the native line is thin and translucent; it
follows the original opacity and blinking rules.

Validation:

- `android-runtime/deployment-feedback-verification.json`: real Wizard card and
  world input; 6,821 rendered map pixels gain red tint; original three-second
  messages expire while paused; idle/repeat and resident-reset checks pass;
  combat snapshot, step and command history remain unchanged during UI time.
- Posted/expired JPEG evidence: `android-runtime/deployment-feedback-posted.jpg`
  and `android-runtime/deployment-feedback-expired.jpg`.
- `android-runtime/original-controls-full-reference.json`: 881 baseline and
  6,332 TH11 full frames and packed binary observations match historical native
  reference traces. This is component regression, not a comparison against a
  separately running signed official client or proof of all-mechanism fidelity.

Research-only GPU probes confirmed the mask/outline passes and native texture
binding. They are not part of the service and install no production GL hooks.
