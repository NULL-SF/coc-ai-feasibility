/* Component test host: load the unmodified APK library under real Bionic.
 * No gameplay implementation, patch, or replacement imported function.
 * JNI_OnLoad is located for module-base evidence, not invoked without a JVM.
 */
#include <dlfcn.h>
#include <stdio.h>
#include <unistd.h>
#include <stdint.h>
int main(int argc,char **argv) {
  setvbuf(stdout,NULL,_IONBF,0);
  if(argc!=2) { fprintf(stderr,"usage: android_native_host /path/to/libg.so\n");return 2; }
  printf("HOST_PID=%d\n",getpid());
  void *handle=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
  if(!handle) { fprintf(stderr,"DLOPEN_ERROR=%s\n",dlerror());return 1; }
  void *jni=dlsym(handle,"JNI_OnLoad");Dl_info information;
  if(!jni||!dladdr(jni,&information)) { fprintf(stderr,"MODULE_LOOKUP_FAILED\n");return 1; }
  printf("ORIGINAL_LIBG_BASE=%p\nJNI_ONLOAD=%p\nJNI_OFFSET=0x%lx\n",information.dli_fbase,jni,(unsigned long)((uintptr_t)jni-(uintptr_t)information.dli_fbase));
  printf("ORIGINAL_DLOPEN_AND_STATIC_INITIALIZERS_RETURNED\n");
  for(;;) pause();
}
