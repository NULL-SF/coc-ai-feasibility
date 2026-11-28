/* Component test host: load the unmodified APK library under real Bionic.
 * No gameplay implementation, patch, or replacement imported function.
 * JNI_OnLoad is located for module-base evidence, not invoked without a JVM.
 */
#include <dlfcn.h>
#include <stdio.h>
#include <unistd.h>
#include <stdint.h>
#include <sys/prctl.h>
#include <linux/capability.h>
#include <sys/syscall.h>
int main(int argc,char **argv) {
  /* Permit instrumentation of this owned component under host Yama. */
  if (prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0) != 0) return 3;
  setvbuf(stdout,NULL,_IONBF,0);
  if(argc!=2) { fprintf(stderr,"usage: android_native_host /path/to/libg.so\n");return 2; }
  printf("HOST_PID=%d\n",getpid());
  void *handle=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
  if(!handle) { fprintf(stderr,"DLOPEN_ERROR=%s\n",dlerror());return 1; }
  /* Restore debugger access after the library initializes its process flags. */
  if (prctl(PR_SET_DUMPABLE, 1, 0, 0, 0) != 0 ||
      prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0) != 0) return 4;
  /* Match the debugger capability set inside this private user namespace. */
  struct __user_cap_header_struct cap_header = {_LINUX_CAPABILITY_VERSION_3, 0};
  struct __user_cap_data_struct cap_data[2] = {{0}, {0}};
  if (syscall(__NR_capset, &cap_header, cap_data) != 0) return 5;
  void *jni=dlsym(handle,"JNI_OnLoad");Dl_info information;
  if(!jni||!dladdr(jni,&information)) { fprintf(stderr,"MODULE_LOOKUP_FAILED\n");return 1; }
  printf("ORIGINAL_LIBG_BASE=%p\nJNI_ONLOAD=%p\nJNI_OFFSET=0x%lx\n",information.dli_fbase,jni,(unsigned long)((uintptr_t)jni-(uintptr_t)information.dli_fbase));
  printf("ORIGINAL_DLOPEN_AND_STATIC_INITIALIZERS_RETURNED\n");
  void *gadget = dlopen("/extra/lib64/frida-gadget.so", RTLD_NOW | RTLD_LOCAL);
  if (!gadget) { fprintf(stderr, "GADGET_ERROR=%s\n", dlerror()); return 6; }
  printf("GADGET_LOADED\n");
  for(;;) pause();
}
