/* Owned headless Android surface for the unchanged engine's EGL renderer.
 * This creates OS resources only; no game drawing or replacement renderer.
 */
#include <android/native_window.h>
#include <android/hardware_buffer.h>
#include <media/NdkImageReader.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

static AImageReader *reader;

__attribute__((visibility("default"))) int capture_frame(const char *path) {
  AImage *image = NULL;
  media_status_t status = AImageReader_acquireLatestImage(reader, &image);
  if (status != AMEDIA_OK) return status;
  int32_t width, height, row_stride, pixel_stride, length;
  uint8_t *pixels = NULL;
  if (AImage_getWidth(image, &width) || AImage_getHeight(image, &height) ||
      AImage_getPlaneData(image, 0, &pixels, &length) ||
      AImage_getPlaneRowStride(image, 0, &row_stride) ||
      AImage_getPlanePixelStride(image, 0, &pixel_stride)) {
    AImage_delete(image); return -1;
  }
  FILE *file = fopen(path, "wb");
  if (!file) { AImage_delete(image); return -2; }
  fprintf(file, "P6\n%d %d\n255\n", width, height);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      fwrite(pixels + y * row_stride + x * pixel_stride, 1, 3, file);
  fclose(file); AImage_delete(image); return 0;
}

int main(int argc, char **argv) {
  setvbuf(stdout, NULL, _IONBF, 0);
  if (argc != 2) return 2;
  printf("HOST_PID=%d\n", getpid());
  media_status_t status = AImageReader_newWithUsage(1280, 720, AIMAGE_FORMAT_RGBA_8888,
      AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN,
      4, &reader);
  if (status != AMEDIA_OK) { printf("IMAGE_READER_ERROR=%d\n", status); return 3; }
  ANativeWindow *window = NULL;
  status = AImageReader_getWindow(reader, &window);
  if (status != AMEDIA_OK || !window) return 4;
  ANativeWindow_acquire(window); /* Owned reference consumed by original factory. */
  printf("NATIVE_WINDOW=%p\n", window);
  void *handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!handle) { printf("DLOPEN_ERROR=%s\n", dlerror()); return 5; }
  Dl_info info;
  if (!dladdr(dlsym(handle, "JNI_OnLoad"), &info)) return 6;
#ifdef COMPONENT_JAVA_VM
  /* Whole original platform VM-registration entry; supplied by a real ART VM. */
  ((void (*)(JavaVM *))((char *)info.dli_fbase + 0x17c4680))(component_java_vm);
  ((void (*)(jobject))((char *)info.dli_fbase + 0x17c46c0))(component_android_context);
#endif
  printf("ORIGINAL_LIBG_BASE=%p\nORIGINAL_DLOPEN_AND_STATIC_INITIALIZERS_RETURNED\n", info.dli_fbase);
  for (;;) pause();
}
