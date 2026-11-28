/* Same OS-only surface host, invoked from a genuine ART Java process. */
#include <jni.h>
#include <stdlib.h>
static JavaVM *component_java_vm;
static jobject component_android_context;
static jclass component_host_class;
static jmethodID component_encode_method;
static jmethodID component_music_method;
#define COMPONENT_JAVA_VM 1
#define main component_render_main
#include "android_render_host.c"
#undef main

JNIEXPORT jint JNI_OnLoad(JavaVM *vm, void *reserved) {
  component_java_vm = vm;
  return JNI_VERSION_1_6;
}

/* Attach the native RPC caller at the OS boundary; no fake JNI implementation. */
__attribute__((visibility("default"))) int attach_component_thread(void) {
  JNIEnv *env = NULL;
  return (*component_java_vm)->AttachCurrentThread(component_java_vm, &env, NULL);
}

JNIEXPORT void JNICALL Java_OfflineBattleHost_start(JNIEnv *env, jclass type, jstring path, jobject context) {
  component_host_class = (*env)->NewGlobalRef(env, type);
  component_encode_method = (*env)->GetStaticMethodID(env, type, "encodeImage", "([IIII)[B");
  component_music_method = (*env)->GetStaticMethodID(env, type, "isPlayingUserMusic", "()Z");
  component_android_context = (*env)->NewGlobalRef(env, context);
  const char *libpath = (*env)->GetStringUTFChars(env, path, NULL);
  char *args[] = {"offline-art-component", (char *)libpath};
  component_render_main(2, args);
  (*env)->ReleaseStringUTFChars(env, path, libpath);
}

/* JPEG is only a transport encoding of the original GPU pixels. */
static unsigned char *component_jpeg;
static size_t component_jpeg_capacity;
static int component_jpeg_length;
__attribute__((visibility("default"))) int encode_component_rgba(const unsigned char *rgba, int width, int height, int quality) {
  JNIEnv *env = NULL;
  component_jpeg_length = 0;
  if ((*component_java_vm)->AttachCurrentThread(component_java_vm, &env, NULL) != JNI_OK || !component_host_class) return -1;
  size_t count = (size_t)width * height;
  jint *argb = malloc(count * sizeof(jint));
  if (!argb) return -2;
  for (int y=0;y<height;y++) for(int x=0;x<width;x++) {
    const unsigned char *p=rgba+4*((height-1-y)*width+x);
    argb[y*width+x]=(jint)(0xff000000u|((unsigned)p[0]<<16)|((unsigned)p[1]<<8)|p[2]);
  }
  jintArray colors=(*env)->NewIntArray(env,count);
  if (!colors) {free(argb);return -3;}
  (*env)->SetIntArrayRegion(env,colors,0,count,argb);free(argb);
  jbyteArray bytes=(*env)->CallStaticObjectMethod(env,component_host_class,component_encode_method,colors,width,height,quality);
  (*env)->DeleteLocalRef(env,colors);
  if ((*env)->ExceptionCheck(env)) {(*env)->ExceptionDescribe(env);(*env)->ExceptionClear(env);return -4;}
  if (!bytes) return -5;
  int length=(*env)->GetArrayLength(env,bytes);
  if ((size_t)length>component_jpeg_capacity) {
    unsigned char *next=realloc(component_jpeg,length);
    if (!next) {(*env)->DeleteLocalRef(env,bytes);return -6;}
    component_jpeg=next;component_jpeg_capacity=length;
  }
  (*env)->GetByteArrayRegion(env,bytes,0,length,(jbyte*)component_jpeg);
  (*env)->DeleteLocalRef(env,bytes);component_jpeg_length=length;return length;
}
__attribute__((visibility("default"))) const void *component_jpeg_data(void) {return component_jpeg;}

/* OS query only: the isolated component has no GameApp Activity. */
__attribute__((visibility("default"))) int component_is_playing_user_music(void) {
  JNIEnv *env = NULL;
  if ((*component_java_vm)->AttachCurrentThread(component_java_vm, &env, NULL) != JNI_OK) return -1;
  jboolean active=(*env)->CallStaticBooleanMethod(env,component_host_class,component_music_method);
  if ((*env)->ExceptionCheck(env)) {(*env)->ExceptionDescribe(env);(*env)->ExceptionClear(env);return -1;}
  return active ? 1 : 0;
}
