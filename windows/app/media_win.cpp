// The S842 profile is text-only. No media URL transport or external decoders.
#include "xenithium/util/fetch.hpp"
#include "xenithium/util/video.hpp"
#include "xenithium/util/tls.hpp"
#include <cctype>

namespace xenithium::util {
static bool no_media(std::string& e){e="Media input is disabled in S842 for Windows";return false;}
bool tls::available(std::string*e){if(e)no_media(*e);return false;}
bool load_media_url(const std::string&,const FetchOptions&,std::string&,std::string&e){return no_media(e);}
std::vector<std::string> split_domains(const std::string&s){
 std::vector<std::string> v;std::string part;
 for(unsigned char c:s){
  if(c==','||std::isspace(c)){if(!part.empty())v.push_back(part);part.clear();}
  else part+=static_cast<char>(std::tolower(c));
 }
 if(!part.empty())v.push_back(part);return v;
}
bool find_video_tools(const std::string&,VideoTools&,std::string&e){return no_media(e);}
bool probe_video(const std::string&,const VideoTools&,double,VideoInfo&,std::string&e){return no_media(e);}
bool decode_video_frames(const std::string&,const VideoTools&,const std::vector<int64_t>&,double,const std::function<bool(size_t,Image&&)>&,size_t&n,std::string&e){n=0;return no_media(e);}
bool decode_image_ffmpeg(const std::string&,const VideoTools&,double,Image&,std::string&e){return no_media(e);}
std::string data_url_type(const std::string&){return {};}
std::vector<std::string> ffmpeg_install_paths(){return {};}
}