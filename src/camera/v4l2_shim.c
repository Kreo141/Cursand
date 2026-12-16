#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#define MAX_V4L2_BUFFERS 4

typedef struct {
    void *start;
    size_t length;
} v4l2_buf_map_t;

typedef struct {
    int fd;
    uint32_t width;
    uint32_t height;
    uint32_t pixelformat;
    uint32_t n_buffers;
    int streaming;
    v4l2_buf_map_t buffers[MAX_V4L2_BUFFERS];
} v4l2_cam_t;

static int xioctl(int fd, unsigned long request, void *arg) {
    int r;
    do {
        r = ioctl(fd, request, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

static int try_set_format(int fd, uint32_t width, uint32_t height, uint32_t fourcc,
                          uint32_t *out_w, uint32_t *out_h, uint32_t *out_fourcc) {
    struct v4l2_format fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = width;
    fmt.fmt.pix.height = height;
    fmt.fmt.pix.pixelformat = fourcc;
    fmt.fmt.pix.field = V4L2_FIELD_ANY;

    if (xioctl(fd, VIDIOC_S_FMT, &fmt) == -1) {
        return -1;
    }
    if (fmt.fmt.pix.pixelformat != fourcc) {
        return -1;
    }
    *out_w = fmt.fmt.pix.width;
    *out_h = fmt.fmt.pix.height;
    *out_fourcc = fmt.fmt.pix.pixelformat;
    return 0;
}

v4l2_cam_t *v4l2_cam_open(uint32_t index, uint32_t req_width, uint32_t req_height, uint32_t req_fps,
                          uint32_t *out_width, uint32_t *out_height, uint32_t *out_fourcc) {
    char path[64];
    snprintf(path, sizeof(path), "/dev/video%u", index);

    int fd = open(path, O_RDWR | O_NONBLOCK, 0);
    if (fd < 0) {
        return NULL;
    }

    struct v4l2_capability cap;
    memset(&cap, 0, sizeof(cap));
    if (xioctl(fd, VIDIOC_QUERYCAP, &cap) == -1) {
        close(fd);
        return NULL;
    }
    uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
    if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING)) {
        close(fd);
        return NULL;
    }

    uint32_t width = 0, height = 0, fourcc = 0;
    if (try_set_format(fd, req_width, req_height, V4L2_PIX_FMT_MJPEG, &width, &height, &fourcc) != 0) {
        if (try_set_format(fd, req_width, req_height, V4L2_PIX_FMT_YUYV, &width, &height, &fourcc) != 0) {
            close(fd);
            return NULL;
        }
    }

    if (req_fps > 0) {
        struct v4l2_streamparm parm;
        memset(&parm, 0, sizeof(parm));
        parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        parm.parm.capture.timeperframe.numerator = 1;
        parm.parm.capture.timeperframe.denominator = req_fps;
        (void)xioctl(fd, VIDIOC_S_PARM, &parm);
    }

#ifdef V4L2_CID_EXPOSURE_AUTO_PRIORITY
    {
        struct v4l2_control ctrl;
        memset(&ctrl, 0, sizeof(ctrl));
        ctrl.id = V4L2_CID_EXPOSURE_AUTO_PRIORITY;
        ctrl.value = 0;
        (void)xioctl(fd, VIDIOC_S_CTRL, &ctrl);
    }
#endif

    struct v4l2_requestbuffers req;
    memset(&req, 0, sizeof(req));
    req.count = MAX_V4L2_BUFFERS;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &req) == -1 || req.count == 0) {
        close(fd);
        return NULL;
    }

    v4l2_cam_t *cam = (v4l2_cam_t *)calloc(1, sizeof(v4l2_cam_t));
    if (!cam) {
        close(fd);
        return NULL;
    }
    cam->fd = fd;
    cam->width = width;
    cam->height = height;
    cam->pixelformat = fourcc;
    cam->n_buffers = req.count > MAX_V4L2_BUFFERS ? MAX_V4L2_BUFFERS : req.count;

    for (uint32_t i = 0; i < cam->n_buffers; i++) {
        struct v4l2_buffer buf;
        memset(&buf, 0, sizeof(buf));
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (xioctl(fd, VIDIOC_QUERYBUF, &buf) == -1) {
            goto fail;
        }
        void *mapped = mmap(NULL, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, buf.m.offset);
        if (mapped == MAP_FAILED) {
            goto fail;
        }
        cam->buffers[i].start = mapped;
        cam->buffers[i].length = buf.length;
    }

    for (uint32_t i = 0; i < cam->n_buffers; i++) {
        struct v4l2_buffer buf;
        memset(&buf, 0, sizeof(buf));
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (xioctl(fd, VIDIOC_QBUF, &buf) == -1) {
            goto fail;
        }
    }

    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_STREAMON, &type) == -1) {
        goto fail;
    }
    cam->streaming = 1;

    *out_width = width;
    *out_height = height;
    *out_fourcc = (fourcc == V4L2_PIX_FMT_MJPEG) ? 1u : 2u;
    return cam;

fail:
    for (uint32_t i = 0; i < cam->n_buffers; i++) {
        if (cam->buffers[i].start && cam->buffers[i].start != MAP_FAILED) {
            munmap(cam->buffers[i].start, cam->buffers[i].length);
        }
    }
    close(fd);
    free(cam);
    return NULL;
}

int v4l2_cam_grab(v4l2_cam_t *cam, int timeout_ms, const uint8_t **out_ptr, size_t *out_len,
                  uint32_t *out_index) {
    if (!cam) {
        return -1;
    }

    struct pollfd pfd;
    pfd.fd = cam->fd;
    pfd.events = POLLIN;
    pfd.revents = 0;

    int pr;
    do {
        pr = poll(&pfd, 1, timeout_ms);
    } while (pr == -1 && errno == EINTR);

    if (pr == 0) {
        return 0;
    }
    if (pr < 0) {
        return -1;
    }

    struct v4l2_buffer buf;
    memset(&buf, 0, sizeof(buf));
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;

    if (xioctl(cam->fd, VIDIOC_DQBUF, &buf) == -1) {
        if (errno == EAGAIN) {
            return 0;
        }
        return -1;
    }

    if (buf.index >= cam->n_buffers || buf.bytesused == 0) {
        (void)xioctl(cam->fd, VIDIOC_QBUF, &buf);
        return 0;
    }

    *out_ptr = (const uint8_t *)cam->buffers[buf.index].start;
    *out_len = buf.bytesused;
    *out_index = buf.index;
    return 1;
}

int v4l2_cam_release_frame(v4l2_cam_t *cam, uint32_t index) {
    if (!cam || index >= cam->n_buffers) {
        return -1;
    }
    struct v4l2_buffer buf;
    memset(&buf, 0, sizeof(buf));
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    buf.index = index;
    return xioctl(cam->fd, VIDIOC_QBUF, &buf);
}

void v4l2_cam_close(v4l2_cam_t *cam) {
    if (!cam) {
        return;
    }
    if (cam->streaming) {
        enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        (void)xioctl(cam->fd, VIDIOC_STREAMOFF, &type);
        cam->streaming = 0;
    }
    for (uint32_t i = 0; i < cam->n_buffers; i++) {
        if (cam->buffers[i].start && cam->buffers[i].start != MAP_FAILED) {
            munmap(cam->buffers[i].start, cam->buffers[i].length);
        }
    }
    if (cam->fd >= 0) {
        close(cam->fd);
    }
    free(cam);
}
