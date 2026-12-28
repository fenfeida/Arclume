#pragma once
// Single listener, single I/O thread. The event queue can wake that thread
// from any engine thread via a connected, loopback-only UDP socket.
#include <winsock2.h>
#include <ws2tcpip.h>
#include <cstdint>
#include <cstddef>
#include <cerrno>
using ssize_t=std::ptrdiff_t;
constexpr unsigned EPOLLIN=1, EPOLLOUT=4, EPOLLERR=8, EPOLLHUP=16, EPOLLRDHUP=8192;
constexpr int EPOLL_CTL_ADD=1, EPOLL_CTL_DEL=2, EPOLL_CTL_MOD=3;
constexpr int SOCK_NONBLOCK=0,SOCK_CLOEXEC=0,EFD_NONBLOCK=0,EFD_CLOEXEC=0,EPOLL_CLOEXEC=0;
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
struct epoll_event{uint32_t events; struct {void*ptr;}data;};
bool net_init();
int net_socket(int,int,int);
int net_accept4(int,sockaddr*,int*,int);
int net_bind(int,const sockaddr*,size_t);
int net_listen(int,int);
int net_close(int);
int net_send(int,const void*,size_t,int);
int net_recv(int,void*,size_t,int);
inline int net_write(int fd,const void*p,size_t n){return net_send(fd,p,n,0);}
inline int net_read(int fd,void*p,size_t n){return net_recv(fd,p,n,0);}
int eventfd(int,int);
int epoll_create1(int);
int epoll_ctl(int,int,int,epoll_event*);
int epoll_wait(int,epoll_event*,int,int);