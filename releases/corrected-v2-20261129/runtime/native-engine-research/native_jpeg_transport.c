/* Transport-only JPEG encoder. Consumes actual original GPU RGBA pixels.
 * No game state, drawing, scaling or simulation logic is implemented here.
 * Uses the pinned guest's system libjpeg, avoiding JNI arrays/Bitmap copies.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <setjmp.h>
#include <dlfcn.h>
#include <pthread.h>
#include <string.h>
#include <time.h>
#include <jpeglib.h>

static unsigned char *output;
static unsigned long output_size;
struct codec_error { struct jpeg_error_mgr base; jmp_buf recovery; };
static void fail(j_common_ptr c) {
  longjmp(((struct codec_error *)c->err)->recovery, 1);
}

__attribute__((visibility("default"))) int encode_rgba_jpeg(
    const unsigned char *rgba, int width, int height, int quality) {
  static void *library;
  if (!rgba || width < 1 || width > 4096 || height < 1 || height > 4096 || quality < 1 || quality > 100) return -1;
  if (!library) library = dlopen("/system/lib64/libjpeg.so", RTLD_NOW | RTLD_LOCAL);
  if (!library) return -2;
#define LOAD(name) __typeof__(&name) fn_##name = (__typeof__(&name))dlsym(library, #name); if (!fn_##name) return -3
  LOAD(jpeg_std_error); LOAD(jpeg_CreateCompress); LOAD(jpeg_mem_dest);
  LOAD(jpeg_set_defaults); LOAD(jpeg_set_quality); LOAD(jpeg_start_compress);
  LOAD(jpeg_write_scanlines); LOAD(jpeg_finish_compress); LOAD(jpeg_destroy_compress);
  struct jpeg_compress_struct c = {0};
  struct codec_error error;
  c.err = fn_jpeg_std_error(&error.base);
  error.base.error_exit = fail;
  if (setjmp(error.recovery)) { if(c.mem) fn_jpeg_destroy_compress(&c); return -4; }
  fn_jpeg_CreateCompress(&c, JPEG_LIB_VERSION, sizeof(c));
  free(output); output = NULL; output_size = 0;
  fn_jpeg_mem_dest(&c, &output, &output_size);
  c.image_width = width; c.image_height = height;
  c.input_components = 4; c.in_color_space = JCS_EXT_RGBA;
  fn_jpeg_set_defaults(&c);
  fn_jpeg_set_quality(&c, quality, TRUE);
  fn_jpeg_start_compress(&c, TRUE);
  while (c.next_scanline < c.image_height) {
    // Match the existing browser's orientation without a full-image copy.
    JSAMPROW row = (JSAMPROW)(rgba + (size_t)(height-1-c.next_scanline)*width*4);
    if(fn_jpeg_write_scanlines(&c, &row, 1) != 1) {fn_jpeg_destroy_compress(&c); return -5;}
  }
  fn_jpeg_finish_compress(&c);
  fn_jpeg_destroy_compress(&c);
  return (int)output_size;
}
__attribute__((visibility("default"))) const void *rgba_jpeg_data(void) {return output;}

/* The worker owns CPU copies only. It never touches the engine, GPU staging
 * memory or simulation thread. Visual queue replaces stale pending images;
 * observations have an independent lossless per-tick archive. */
static pthread_mutex_t gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ready = PTHREAD_COND_INITIALIZER;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static unsigned char *pending, *working, *published;
static size_t rgba_capacity, working_capacity, published_capacity;
static int pending_width, pending_height, pending_quality, pending_valid, worker_error;
static uint64_t sequence, pending_sequence, published_sequence, pending_step, published_step, pending_camera, published_camera;
static int published_length;

static void *encoder_worker(void *unused) {
  for (;;) {
    pthread_mutex_lock(&gate);
    while (!pending_valid) pthread_cond_wait(&ready, &gate);
    unsigned char *swap = working; working = pending; pending = swap;
    size_t capacity = working_capacity; working_capacity = rgba_capacity; rgba_capacity = capacity;
    int width=pending_width, height=pending_height, quality=pending_quality;
    uint64_t seq=pending_sequence, step=pending_step, camera=pending_camera;
    pending_valid=0;
    pthread_mutex_unlock(&gate);
    int length=encode_rgba_jpeg(working,width,height,quality);
    pthread_mutex_lock(&gate);
    if(length>0) {
      if(published_capacity<(size_t)length) {
        unsigned char *next=realloc(published,length);
        if(next) {published=next;published_capacity=length;} else length=-6;
      }
      if(length>0) {
        memcpy(published,output,length);
        published_length=length;published_sequence=seq;published_step=step;published_camera=camera;
      }
    }
    if(length<0) worker_error=length;
    pthread_cond_broadcast(&ready);
    pthread_mutex_unlock(&gate);
  }
  return NULL;
}
static void start_worker(void) {
  pthread_t thread;
  if(pthread_create(&thread,NULL,encoder_worker,NULL)) worker_error=-7;
  else pthread_detach(thread);
}
__attribute__((visibility("default"))) uint64_t submit_rgba_jpeg(
    const unsigned char *rgba,int width,int height,int quality,uint64_t step,uint64_t camera) {
  if(!rgba||width<1||width>4096||height<1||height>4096||quality<1||quality>100) return 0;
  pthread_once(&once,start_worker);
  size_t size=(size_t)width*height*4;
  pthread_mutex_lock(&gate);
  if(worker_error) {pthread_mutex_unlock(&gate);return 0;}
  if(rgba_capacity<size) {
    unsigned char *next=realloc(pending,size);
    if(!next) {pthread_mutex_unlock(&gate);return 0;}
    pending=next;rgba_capacity=size;
  }
  memcpy(pending,rgba,size);
  pending_width=width;pending_height=height;pending_quality=quality;
  pending_step=step;pending_camera=camera;pending_sequence=++sequence;pending_valid=1;
  pthread_cond_broadcast(&ready);
  uint64_t result=sequence;
  pthread_mutex_unlock(&gate);
  return result;
}
__attribute__((visibility("default"))) int copy_latest_jpeg(
    unsigned char *destination,int capacity,uint64_t minimum_sequence,int timeout_ms) {
  struct timespec deadline;clock_gettime(CLOCK_REALTIME,&deadline);
  deadline.tv_sec+=timeout_ms/1000;
  deadline.tv_nsec+=(timeout_ms%1000)*1000000L;
  if(deadline.tv_nsec>=1000000000L) {deadline.tv_sec++;deadline.tv_nsec-=1000000000L;}
  pthread_mutex_lock(&gate);
  while(!worker_error&&(!published_length||published_sequence<minimum_sequence)) {
    if(!timeout_ms||pthread_cond_timedwait(&ready,&gate,&deadline)) break;
  }
  int result=0;
  if(worker_error) result=worker_error;
  else if(published_length&&published_sequence>=minimum_sequence) {
    if(capacity<published_length+24) result=-8;
    else {
      memcpy(destination,&published_sequence,8);memcpy(destination+8,&published_step,8);
      memcpy(destination+16,&published_camera,8);memcpy(destination+24,published,published_length);result=published_length+24;
    }
  }
  pthread_mutex_unlock(&gate);
  return result;
}

/* Read readiness using the SAME original mutex as 0x131ff20. Do not consume
 * its completion token here; the original wait consumes it before mapping. */
__attribute__((visibility("default"))) int original_copy_ready(uint64_t base,uint64_t command) {
  unsigned char *p=(unsigned char*)(uintptr_t)command;
  void (*lock)(void*)=(void*)(uintptr_t)(base+0x17ce760);
  void (*unlock)(void*)=(void*)(uintptr_t)(base+0x17ce770);
  lock(p+0xb8);
  int ready=*(int*)(p+0x110)>0;
  unlock(p+0xb8);
  return ready;
}
