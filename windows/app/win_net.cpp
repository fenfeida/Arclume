#include "win_net.hpp"
#include <algorithm>
#include <vector>
#include <climits>
namespace {
constexpr int reactor=INT_MAX;
std::vector<WSAPOLLFD> fds;
std::vector<void*> tags;
int win_error(){
 switch(WSAGetLastError()){
  case WSAEWOULDBLOCK:errno=EAGAIN;break;
  case WSAEINTR:errno=EINTR;break;
  case WSAEADDRINUSE:errno=EADDRINUSE;break;
  case WSAEACCES:errno=EACCES;break;
  case WSAECONNRESET:errno=ECONNRESET;break;
  default:errno=EIO;
 }
 return -1;
}
int wrap(SOCKET s){
 if(s==INVALID_SOCKET)return win_error();
 if(s>=SOCKET(reactor)){closesocket(s);errno=EMFILE;return -1;}
 u_long yes=1;
 if(ioctlsocket(s,FIONBIO,&yes)==SOCKET_ERROR){win_error();closesocket(s);return -1;}
 return static_cast<int>(s);
}
}
bool net_init(){
 struct Startup{
  WSADATA data{};bool ok=WSAStartup(MAKEWORD(2,2),&data)==0;
  ~Startup(){if(ok)WSACleanup();}
 };
 static Startup init;
 return init.ok;
}
int net_socket(int af,int type,int protocol){
 return wrap(WSASocketW(af,type,protocol,nullptr,0,WSA_FLAG_OVERLAPPED|WSA_FLAG_NO_HANDLE_INHERIT));
}
int net_accept4(int fd,sockaddr*a,int*len,int){return wrap(accept(fd,a,len));}
int net_bind(int fd,const sockaddr*a,size_t len){
 if(a->sa_family!=AF_INET || reinterpret_cast<const sockaddr_in*>(a)->sin_addr.s_addr!=htonl(INADDR_LOOPBACK)){errno=EACCES;return -1;}
 return bind(fd,a,(int)len)==SOCKET_ERROR?win_error():0;
}
int net_listen(int fd,int n){return listen(fd,n)==SOCKET_ERROR?win_error():0;}
int net_close(int fd){
 if(fd==reactor){fds.clear();tags.clear();return 0;}
 return closesocket(fd);
}
int net_send(int fd,const void*p,size_t n,int flags){
 int k=send(fd,static_cast<const char*>(p),static_cast<int>(std::min<size_t>(n,INT_MAX)),flags);
 return k==SOCKET_ERROR?win_error():k;
}
int net_recv(int fd,void*p,size_t n,int flags){
 int k=recv(fd,static_cast<char*>(p),static_cast<int>(std::min<size_t>(n,INT_MAX)),flags);
 return k==SOCKET_ERROR?win_error():k;
}
int eventfd(int,int){
 int s=net_socket(AF_INET,SOCK_DGRAM,IPPROTO_UDP);if(s<0)return -1;
 sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
 auto a=reinterpret_cast<sockaddr*>(&addr);int len=sizeof addr;
 if(net_bind(s,a,len)||getsockname(s,a,&len)||connect(s,a,len)){
  win_error();closesocket(s);return -1;
 }
 return s;
}
int epoll_create1(int){fds.clear();tags.clear();return reactor;}
int epoll_ctl(int ep,int op,int fd,epoll_event* ev){
 if(ep!=reactor){errno=EBADF;return -1;}
 size_t i=0;
 for(;i<fds.size();i++)if(fds[i].fd==SOCKET(fd))break;
 if(op==EPOLL_CTL_ADD){
  if(i<fds.size()){errno=EEXIST;return -1;}
  fds.push_back({SOCKET(fd),0,0});tags.push_back(nullptr);
 }else if(i==fds.size()){errno=ENOENT;return -1;}
 if(op==EPOLL_CTL_DEL){
  fds[i]=fds.back();tags[i]=tags.back();fds.pop_back();tags.pop_back();return 0;
 }
 fds[i].events=short(((ev->events&EPOLLIN)?POLLRDNORM:0)|((ev->events&EPOLLOUT)?POLLWRNORM:0));
 tags[i]=ev->data.ptr;
 return 0;
}
int epoll_wait(int ep,epoll_event*out,int cap,int ms){
 if(ep!=reactor||fds.empty()||cap<=0){errno=EINVAL;return -1;}
 int n=WSAPoll(fds.data(),(ULONG)fds.size(),ms);
 if(n==SOCKET_ERROR)return win_error();
 int j=0;
 for(size_t i=0;i<fds.size()&&j<n&&j<cap;i++){
  auto e=fds[i].revents;
  if(!e)continue;
  unsigned ready=0;
  if(e&POLLIN)ready|=EPOLLIN;
  if(e&POLLOUT)ready|=EPOLLOUT;
  if(e&POLLHUP)ready|=EPOLLHUP;
  if(e&(POLLERR|POLLNVAL))ready|=EPOLLERR;
  out[j++]={ready,{tags[i]}};
 }
 return j;
}