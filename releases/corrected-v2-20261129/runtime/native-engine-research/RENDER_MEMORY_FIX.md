# Original GPU resource lifecycle and guest OOM, 2026-11-13

The guest has 3072 MB RAM. Android's kernel killed native PID 8927 at
21:16:00 after sustained reclaim thrashing and low swap. The kernel reported
1,556,900 kB anonymous RSS and 462,908 swapped pages (about 1.85 GB).
Evidence: `android-runtime/oom-8927-logcat.txt`; the last battle observations
were preserved in `android-runtime/oom-battle-1794575809.json.gz`.

The offscreen renderer invoked Stage rendering and pass push/pop, but omitted
the GPU context's per-frame resource lifecycle. Original caller
0x12ddcc9 invokes context vtable +0xb8 before encoding; 0x12dde54 invokes
+0xc0 after submission. In the GLES backend these dispatch through
0x131c990 / 0x131c9c0 to shared implementations 0x11cb340 / 0x11cb360.
The former drains retired resources and increments context+0x2c4; the latter
maintains the resource pool. Pass pop 0x11cc650 does not perform this work.

The offscreen path now pairs those original shared implementations around
Stage rendering and texture readback submission, with finally cleanup. The
window wrapper also touches a swapchain not present in this component, so
calling the entire wrapper is not valid (independent research test raised
an access violation). No host writes to pool internals or manual freeing of
GPU objects were added.

Independent TH11 paused-scene measurements, PID 9209, 1280x720:

| Path | Frames | RSS before / after (kB) | Time |
|---|---:|---:|---:|
| Previous | 600 | 466752 / 518904 | 19.86 s |
| Original lifecycle, warmup | 600 | 529724 / 540844 | 19.62 s |
| Original lifecycle, sustained | 1200 | 540844 / 540516 | 36.66 s |

All measurements had zero VmSwap. The renderer replacement temporarily
retains old allocations, so absolute before/after RSS across replacements
is not a clean process-to-process comparison; sustained growth within each
run is the useful result. This verifies this fixed-scene leak, not absence
of every source of stutter or all possible scene-specific leaks.

Simulation tick scheduling and observation capture are unchanged. This
comparison does not establish signed official-client equivalence.

Deployment validation: production service restarted with the fix; PID 9286.
Full reference comparison passed: 881 baseline frames and 6332 TH11 frames,
including packed observations. Browser interaction checks on port 8766 passed
(selection, native army scroll, deployment, camera drag, long press/release),
with no page errors. See `android-runtime/original-controls-full-reference.json`
and `android-runtime/original-controls-browser.json`.
