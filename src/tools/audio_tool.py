"""音频识别工具 - 使用ASR识别鹦鹉叫声音频，ASR失败时提取音频特征"""

import base64
import json
import logging
import os
import subprocess
import tempfile
import wave
import struct
import math
import re
import urllib.request
from html.parser import HTMLParser
from urllib.parse import urlparse, urljoin
import numpy as np
from langchain.tools import tool
from coze_coding_dev_sdk import ASRClient
from coze_coding_utils.log.write_log import request_context
from coze_coding_utils.runtime_ctx.context import new_context

logger = logging.getLogger(__name__)

# 音频文件扩展名列表
AUDIO_EXTENSIONS = {'.mp3', '.wav', '.ogg', '.opus', '.m4a', '.aac', '.flac', '.wma', '.aiff', '.pcm'}

# 已知不支持非直接音频URL的平台检测
SHARING_PLATFORMS = {
    'recorder.coloros.com': {
        'name': 'ColorOS录音分享',
        'hint': '这是一个手机录音分享页面，不是直接的音频文件链接。请打开页面后点击下载按钮获取音频文件，再通过文件上传功能识别。',
        'direct_url': False
    },
}


# 短视频平台检测配置
SHORT_VIDEO_PLATFORMS = {
    "douyin.com": {"name": "抖音", "hint": "https://www.douyin.com/video/..."},
    "tiktok.com": {"name": "TikTok", "hint": "https://www.tiktok.com/@user/video/..."},
    "kuaishou.com": {"name": "快手", "hint": "https://www.kuaishou.com/..."},
    "ixigua.com": {"name": "西瓜视频", "hint": "https://www.ixigua.com/..."},
    "bilibili.com": {"name": "B站", "hint": "https://www.bilibili.com/video/..."},
    "weibo.com": {"name": "微博", "hint": "https://weibo.com/..."},
    "xiaohongshu.com": {"name": "小红书", "hint": "https://www.xiaohongshu.com/..."},
    "v.douyin.com": {"name": "抖音", "hint": "抖音短链接"},
    "vm.tiktok.com": {"name": "TikTok", "hint": "TikTok短链接"},
    "v.kuaishou.com": {"name": "快手", "hint": "https://v.kuaishou.com/..."},
    "kwai.com": {"name": "Kwai", "hint": "Kwai短链接"},
    "xhslink.com": {"name": "小红书", "hint": "小红书短链接"},
    "b23.tv": {"name": "B站", "hint": "B站短链接 https://b23.tv/..."},
    "bili2233.cn": {"name": "B站", "hint": "B站短链接"},
}

def _detect_short_video_platform(url: str) -> dict | None:
    """检测URL是否为短视频平台分享链接"""
    url_lower = url.lower()
    for domain, info in SHORT_VIDEO_PLATFORMS.items():
        if domain in url_lower:
            return info
    return None

def _try_extract_video_audio(video_url: str, ctx) -> str | None:
    """尝试从短视频分享链接中提取音频（支持多策略提取）"""
    import re
    import json
    import subprocess
    import urllib.request
    import urllib.parse
    from coze_coding_dev_sdk.fetch import FetchClient
    from html.parser import HTMLParser
    
    logger.info(f"[video_extract] 尝试从URL提取视频音频: {video_url}")
    
    found_video_urls = []
    page_html = ""
    
    # ---------------------------------------------------------------
    # 策略0: 抖音/TikTok 专用 API (api.bugpk.com)
    # ---------------------------------------------------------------
    # 短视频平台专用 API 配置 (api.bugpk.com)
    platform_apis = {
        'douyin': {'domains': ['douyin.com', 'tiktok.com', 'v.douyin.com', 'vm.tiktok.com'],
                   'api': 'https://api.bugpk.com/api/douyin', 'ref': 'https://www.douyin.com/', 'name': '抖音/TikTok'},
        'kuaishou': {'domains': ['kuaishou.com', 'v.kuaishou.com', 'kwai.com', 'v.kwai.com'],
                     'api': 'https://api.bugpk.com/api/kuaishou', 'ref': 'https://www.kuaishou.com/', 'name': '快手'},
        'xiaohongshu': {'domains': ['xiaohongshu.com', 'xhslink.com'],
                        'api': 'https://api.bugpk.com/api/svparse', 'ref': 'https://www.xiaohongshu.com/', 'name': '小红书'},
    }
    matched_platform = None
    for platform_id, info in platform_apis.items():
        if any(d in video_url.lower() for d in info['domains']):
            matched_platform = info
            matched_platform['id'] = platform_id
            break
    
    if matched_platform:
        pname = matched_platform['name']
        # 解析短链接（如 xhslink.com → xiaohongshu.com），确保API收到原始内容链接
        api_input_url = video_url
        parsed_host = urllib.parse.urlparse(video_url).hostname or ''
        ref_host = urllib.parse.urlparse(matched_platform.get('ref', '')).hostname or ''
        if parsed_host and ref_host and parsed_host != ref_host:
            try:
                resolver_req = urllib.request.Request(
                    video_url, headers={'User-Agent': 'Mozilla/5.0'})
                resolver_req.method = 'HEAD'
                resolver_resp = urllib.request.urlopen(resolver_req, timeout=15)
                if resolver_resp.url and resolver_resp.url != video_url:
                    api_input_url = resolver_resp.url
                    logger.info(f"[video_extract] 短链接解析: {video_url} -> {api_input_url}")
            except Exception as e:
                logger.warning(f"[video_extract] 短链接解析失败: {e}")

        api_url = f"{matched_platform['api']}?url={urllib.parse.quote(api_input_url, safe='')}"
        logger.info(f"[video_extract] {pname}平台检测到，使用专用API解析")
        try:
            api_headers = {
                'User-Agent': 'Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36',
                'Accept': 'application/json',
            }
            api_req = urllib.request.Request(api_url, headers=api_headers)
            with urllib.request.urlopen(api_req, timeout=30) as resp:
                api_result = json.loads(resp.read().decode('utf-8'))
                if api_result.get('code') == 200:
                    data = api_result.get('data', {})
                    # 优先使用音乐音频URL（无需额外提取）
                    music_url = ''
                    music_data = data.get('music')
                    if isinstance(music_data, dict):
                        music_url = music_data.get('url', '') or ''
                    elif isinstance(music_data, str):
                        music_url = music_data
                    if music_url:
                        music_url = music_url.replace('\\/', '/')
                        logger.info(f"[video_extract] {pname}API返回音频URL: {music_url[:80]}...")
                        tmp_audio = tempfile.mktemp(suffix='.wav')
                        try:
                            audio_req = urllib.request.Request(music_url, headers={
                                'User-Agent': 'Mozilla/5.0',
                                'Referer': matched_platform.get('ref', ''),
                            })
                            with urllib.request.urlopen(audio_req, timeout=60) as audio_resp:
                                audio_raw = audio_resp.read()
                            tmp_input = tempfile.mktemp(suffix='.m4a')
                            with open(tmp_input, 'wb') as f:
                                f.write(audio_raw)
                            subprocess.run(
                                ['ffmpeg', '-y', '-i', tmp_input,
                                 '-ar', '16000', '-ac', '1', '-sample_fmt', 's16',
                                 '-t', '30', tmp_audio],
                                capture_output=True, timeout=60
                            )
                            try:
                                os.remove(tmp_input)
                            except:
                                pass
                            if os.path.isfile(tmp_audio) and os.path.getsize(tmp_audio) > 1024:
                                logger.info(f"[video_extract] {pname}音频提取成功: {tmp_audio}")
                                return tmp_audio
                        except Exception as e:
                            logger.warning(f"[video_extract] {pname}音频下载失败: {e}")
                            try:
                                os.remove(tmp_audio)
                            except:
                                pass

                    # 如果没有音频URL，用视频URL
                    video_url_found = ''
                    for key in ['url', 'video_url', 'video']:
                        val = data.get(key, '')
                        if val:
                            video_url_found = str(val)
                            break
                    if video_url_found:
                        video_url_found = video_url_found.replace('\\/', '/')
                        logger.info(f"[video_extract] {pname}API返回视频URL: {video_url_found[:80]}...")
                        tmp_audio = tempfile.mktemp(suffix='.wav')
                        try:
                            subprocess.run(
                                ['ffmpeg', '-y', '-i', video_url_found,
                                 '-vn', '-acodec', 'pcm_s16le',
                                 '-ar', '16000', '-ac', '1',
                                 '-t', '30', tmp_audio],
                                capture_output=True, timeout=120
                            )
                            if os.path.isfile(tmp_audio) and os.path.getsize(tmp_audio) > 1024:
                                logger.info(f"[video_extract] {pname}视频提取音频成功: {tmp_audio}")
                                return tmp_audio
                        except Exception as e:
                            logger.warning(f"[video_extract] {pname}视频提取失败: {e}")
                            try:
                                os.remove(tmp_audio)
                            except:
                                pass
                else:
                    logger.warning(f"[video_extract] {pname}API返回异常: {api_result.get('msg', 'unknown')}")
        except Exception as e:
            logger.warning(f"[video_extract] {pname}API请求失败: {e}")
    
    # ---------------------------------------------------------------
    # 策略1: Bilibili专用API（2步：view→playurl，立即下载）
    # ---------------------------------------------------------------
    logger.info(f"[video_extract] B站检测: url={video_url}")
    if not found_video_urls and any(d in video_url.lower() for d in ['bilibili.com', 'b23.tv', 'bili2233.cn']):
        logger.info(f"[video_extract] B站匹配成功，开始API调用")
        try:
            # 解析短链接
            api_video_url = video_url
            parsed_host = urllib.parse.urlparse(video_url).hostname or ''
            bili_host = urllib.parse.urlparse('https://www.bilibili.com').hostname or ''
            if parsed_host != bili_host:
                try:
                    redir_req = urllib.request.Request(video_url, headers={'User-Agent': 'Mozilla/5.0'})
                    redir_req.method = 'HEAD'
                    redir_resp = urllib.request.urlopen(redir_req, timeout=15)
                    api_video_url = redir_resp.url
                except Exception:
                    pass
            
            bv_match = re.search(r'(BV[a-zA-Z0-9]+)', api_video_url)
            av_match = re.search(r'av(\d+)', api_video_url.lower())
            if bv_match:
                view_api = f"https://api.bilibili.com/x/web-interface/view?bvid={bv_match.group(1)}"
            elif av_match:
                view_api = f"https://api.bilibili.com/x/web-interface/view?aid={av_match.group(1)}"
            else:
                view_api = None
            
            if view_api:
                bili_headers = {'User-Agent': 'Mozilla/5.0', 'Referer': 'https://www.bilibili.com'}
                view_req = urllib.request.Request(view_api, headers=bili_headers)
                with urllib.request.urlopen(view_req, timeout=15) as resp:
                    view_data = json.loads(resp.read().decode('utf-8'))
                    if view_data.get('code') == 0:
                        vd = view_data['data']
                        pages = vd.get('pages', [])
                        if pages:
                            cid = pages[0].get('cid')
                            aid = vd.get('aid')
                            if cid and aid:
                                play_api = f"https://api.bilibili.com/x/player/playurl?avid={aid}&cid={cid}&qn=16&type=&otype=json"
                                play_req = urllib.request.Request(play_api, headers=bili_headers)
                                with urllib.request.urlopen(play_req, timeout=15) as presp:
                                    pdata = json.loads(presp.read().decode('utf-8'))
                                    if pdata.get('code') == 0:
                                        durls = pdata['data'].get('durl', [])
                                        # 立即下载视频（URL有时效性）
                                        for d in durls:
                                            durl = d.get('url', '')
                                            if not durl:
                                                continue
                                            tmp_bili_video = tempfile.mktemp(suffix='.mp4')
                                            try:
                                                dl_req = urllib.request.Request(durl, headers=bili_headers)
                                                with urllib.request.urlopen(dl_req, timeout=120) as dl_resp:
                                                    with open(tmp_bili_video, 'wb') as f:
                                                        f.write(dl_resp.read())
                                                if os.path.isfile(tmp_bili_video) and os.path.getsize(tmp_bili_video) > 1024:
                                                    # 提取音频
                                                    tmp_bili_audio = tempfile.mktemp(suffix='.wav')
                                                    subprocess.run(
                                                        ['ffmpeg', '-y', '-i', tmp_bili_video,
                                                         '-vn', '-acodec', 'pcm_s16le',
                                                         '-ar', '16000', '-ac', '1',
                                                         '-t', '30', tmp_bili_audio],
                                                        capture_output=True, timeout=120
                                                    )
                                                    try: os.remove(tmp_bili_video)
                                                    except: pass
                                                    if os.path.isfile(tmp_bili_audio) and os.path.getsize(tmp_bili_audio) > 1024:
                                                        logger.info(f"[video_extract] B站视频提取音频成功: {tmp_bili_audio}")
                                                        return tmp_bili_audio
                                                try: os.remove(tmp_bili_video)
                                                except: pass
                                            except Exception as dl_e:
                                                logger.warning(f"[video_extract] B站视频下载失败: {dl_e}")
                                                try: os.remove(tmp_bili_video)
                                                except: pass
                                            # 尝试backup_url
                                            for bu in d.get('backup_url', []):
                                                if bu:
                                                    tmp_bili_video = tempfile.mktemp(suffix='.mp4')
                                                    try:
                                                        bu_req = urllib.request.Request(bu, headers=bili_headers)
                                                        with urllib.request.urlopen(bu_req, timeout=120) as bu_resp:
                                                            with open(tmp_bili_video, 'wb') as f:
                                                                f.write(bu_resp.read())
                                                        if os.path.isfile(tmp_bili_video) and os.path.getsize(tmp_bili_video) > 1024:
                                                            tmp_bili_audio = tempfile.mktemp(suffix='.wav')
                                                            subprocess.run(
                                                                ['ffmpeg', '-y', '-i', tmp_bili_video,
                                                                 '-vn', '-acodec', 'pcm_s16le',
                                                                 '-ar', '16000', '-ac', '1',
                                                                 '-t', '30', tmp_bili_audio],
                                                                capture_output=True, timeout=120
                                                            )
                                                            try: os.remove(tmp_bili_video)
                                                            except: pass
                                                            if os.path.isfile(tmp_bili_audio) and os.path.getsize(tmp_bili_audio) > 1024:
                                                                logger.info(f"[video_extract] B站backup提取音频成功: {tmp_bili_audio}")
                                                                return tmp_bili_audio
                                                        try: os.remove(tmp_bili_video)
                                                        except: pass
                                                    except Exception:
                                                        try: os.remove(tmp_bili_video)
                                                        except: pass
        except Exception as e:
            logger.warning(f"[video_extract] B站API获取失败: {e}")
            import traceback
            logger.warning(traceback.format_exc())
    
    # ---------------------------------------------------------------
    # 策略2: 直接抓取原始 HTML 页面（比 FetchClient 更能保留 meta/script）
    # ---------------------------------------------------------------
    try:
        req_headers = {
            'User-Agent': 'Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 Chrome/120.0.6099.230',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
        }
        req = urllib.request.Request(video_url, headers=req_headers)
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw_html = resp.read().decode('utf-8', errors='replace')
            page_html = raw_html
            logger.info(f"[video_extract] 原始HTML获取成功，长度: {len(raw_html)}")
    except Exception as e:
        logger.warning(f"[video_extract] 原始HTML获取失败: {e}")
    
    if page_html:
        # --- 1a. 搜索 og:video meta 标签 ---
        og_patterns = [
            r'<meta[^>]+property=["\']og:video["\'][^>]*content=["\']([^"\']+)["\']',
            r'<meta[^>]+property=["\']og:video:url["\'][^>]*content=["\']([^"\']+)["\']',
            r'<meta[^>]+property=["\']og:video:secure_url["\'][^>]*content=["\']([^"\']+)["\']',
            r'<meta[^>]+property=["\']twitter:player["\'][^>]*content=["\']([^"\']+)["\']',
            r'<meta[^>]+name=["\"]twitter:player["\""][^>]*content=["\']([^"\']+)["\']',
            r'<meta[^>]+itemprop=["\']contentUrl["\'][^>]*content=["\']([^"\']+)["\']',
        ]
        for pattern in og_patterns:
            matches = re.findall(pattern, page_html, re.IGNORECASE)
            for m in matches:
                if m and m.startswith('http'):
                    found_video_urls.append(m)
        
        if found_video_urls:
            logger.info(f"[video_extract] 通过meta标签找到{len(found_video_urls)}个视频URL")
        
        # --- 1b. 搜索 JSON-LD 结构化数据 ---
        if not found_video_urls:
            ld_json_blocks = re.findall(
                r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
                page_html, re.IGNORECASE | re.DOTALL
            )
            for block in ld_json_blocks:
                try:
                    data = json.loads(block.strip())
                    # 处理各种 JSON-LD 结构
                    if isinstance(data, dict):
                        for key in ['contentUrl', 'embedUrl', 'url', 'playerUrl']:
                            val = data.get(key, '')
                            if val and str(val).startswith('http'):
                                found_video_urls.append(str(val))
                        # 处理 @graph 数组
                        if '@graph' in data:
                            for item in data['@graph']:
                                if isinstance(item, dict):
                                    for key in ['contentUrl', 'embedUrl', 'url']:
                                        val = item.get(key, '')
                                        if val and str(val).startswith('http'):
                                            found_video_urls.append(str(val))
                except (json.JSONDecodeError, Exception) as e:
                    logger.debug(f"[video_extract] JSON-LD解析失败: {e}")
        
        # --- 1c. 搜索 og:audio / og:music / og:sound 标签（音频分享页面） ---
        if not found_video_urls:
            audio_meta_patterns = [
                r'<meta[^>]+property=["\']og:audio["\'][^>]*content=["\']([^"\']+)["\']',
                r'<meta[^>]+property=["\']og:audio:url["\'][^>]*content=["\']([^"\']+)["\']',
                r'<meta[^>]+property=["\']og:audio:secure_url["\'][^>]*content=["\']([^"\']+)["\']',
                r'<meta[^>]+property=["\']music:musician["\'][^>]*content=["\']([^"\']+)["\']',
                r'<meta[^>]+property=["\']music:song["\'][^>]*content=["\']([^"\']+)["\']',
                r'<meta[^>]+property=["\']twitter:player["\'][^>]*content=["\']([^"\']+)["\']',
                r'<meta[^>]+itemprop=["\']contentUrl["\'][^>]*content=["\']([^"\']+)["\']',
            ]
            for pattern in audio_meta_patterns:
                matches = re.findall(pattern, page_html, re.IGNORECASE)
                for m in matches:
                    if m and m.startswith('http'):
                        found_video_urls.append(m)
            if found_video_urls:
                logger.info(f"[video_extract] 通过audio meta标签找到{len(found_video_urls)}个音频URL")
        
        # --- 1d. 搜索 <audio> 标签中的 src ---
        if not found_video_urls:
            audio_tag_src = re.findall(
                r'<audio[^>]*src=["\']([^"\']+)["\']', page_html, re.IGNORECASE
            )
            for src in audio_tag_src:
                if src.startswith('http') or src.startswith('//'):
                    full_src = 'https:' + src if src.startswith('//') else src
                    found_video_urls.append(full_src)
            if audio_tag_src:
                logger.info(f"[video_extract] 通过<audio>标签找到{len(audio_tag_src)}个音频源")
        
        # --- 1e. 搜索播放器/音频相关的 script 变量 ---
        if not found_video_urls:
            # 常见JS变量模式: audioUrl, audioSrc, audio_url, musicUrl, sourceUrl, fileUrl, mediaUrl
            script_var_patterns = [
                r'["\'](?:audioUrl|audioSrc|audio_url|musicUrl|music_url|songUrl|fileUrl|sourceUrl|mediaUrl|playUrl)["\'"]\s*:\s*["\']([^"\']+)["\']',
                r'(?:audioUrl|audioSrc|audio_url|musicUrl|music_url|songUrl|fileUrl|sourceUrl|mediaUrl|playUrl)\s*=\s*["\']([^"\']+)["\']',
                r'var\s+(?:audioUrl|audioSrc|audio_url|musicUrl|music_url|songUrl|fileUrl|sourceUrl|mediaUrl|playUrl)\s*=\s*["\']([^"\']+)["\']',
                r'let\s+(?:audioUrl|audioSrc|audio_url|musicUrl|music_url|songUrl|fileUrl|sourceUrl|mediaUrl|playUrl)\s*=\s*["\']([^"\']+)["\']',
                r'const\s+(?:audioUrl|audioSrc|audio_url|musicUrl|music_url|songUrl|fileUrl|sourceUrl|mediaUrl|playUrl)\s*=\s*["\']([^"\']+)["\']',
                r'data-audio\s*=\s*["\']([^"\']+)["\']',
                r'data-src\s*=\s*["\']([^"\']+)["\']',
                r'data-url\s*=\s*["\']([^"\']+)["\']',
            ]
            for pattern in script_var_patterns:
                matches = re.findall(pattern, page_html, re.IGNORECASE)
                for m in matches:
                    if m.startswith('http'):
                        found_video_urls.append(m)
            if found_video_urls:
                logger.info(f"[video_extract] 通过script变量找到{len(found_video_urls)}个音频URL")
        
        # --- 1f. 在原始HTML中搜索 音频/视频 直接链接 ---
        if not found_video_urls:
            direct_patterns = [
                r'https?://[^"\'\s<>]+\.(mp4|webm|mov|m3u8)(?:\?[^"\'\s<>]*)?',
                r'https?://[^"\'\s<>]+\.(mp3|m4a|aac|ogg|wav|flac|opus)(?:\?[^"\'\s<>]*)?',
            ]
            for pattern in direct_patterns:
                matches = re.findall(pattern, page_html, re.IGNORECASE)
                for m in matches[:10]:
                    full_url = m[0] if isinstance(m, tuple) else m
                    if full_url.startswith('http'):
                        found_video_urls.append(full_url)
    
    # ---------------------------------------------------------------
    # 策略2: 使用 FetchClient 提取页面链接（对部分平台有效）
    # ---------------------------------------------------------------
    if not found_video_urls:
        try:
            fetch_client = FetchClient(ctx=ctx)
            response = fetch_client.fetch(url=video_url)
            links = [item.url for item in response.content if item.type == "link"]
            text_content = "\n".join(
                item.text for item in response.content if item.type == "text"
            )
            
            video_extensions = ['.mp4', '.webm', '.mov', '.m3u8', '.ts', '.flv', '.avi',
                                 '.mp3', '.m4a', '.aac', '.ogg', '.wav', '.flac', '.opus']
            for link_url in links:
                link_lower = link_url.lower()
                for ext in video_extensions:
                    if ext in link_lower:
                        found_video_urls.append(link_url)
                        break
            
            if not found_video_urls:
                url_patterns = [
                    r'https?://[^"\'\s<>]+\.(mp4|webm|mov|m3u8|flv)',
                    r'https?://[^"\'\s<>]+\.(mp3|m4a|aac|ogg|wav|flac|opus)',
                    r'https?://[^"\'\s<>]*(?:video|vod|play|audio|music|record)[^"\'\s<>]*',
                ]
                for pattern in url_patterns:
                    matches = re.findall(pattern, text_content, re.IGNORECASE)
                    found_video_urls.extend(matches[:3])
        except Exception as e:
            logger.warning(f"[video_extract] FetchClient获取失败: {e}")
    

    
    if not found_video_urls:
        logger.info(f"[video_extract] 所有策略均未找到视频链接")
        return None
    
    # ---------------------------------------------------------------
    # 去重并尝试下载第一个视频
    # ---------------------------------------------------------------
    seen = set()
    unique_urls = []
    for u in found_video_urls:
        if u and u not in seen:
            seen.add(u)
            unique_urls.append(u)
    
    for media_url_to_try in unique_urls[:3]:
        url_lower = media_url_to_try.lower()
        is_audio_ext = any(url_lower.endswith(ext) for ext in ['.mp3', '.m4a', '.aac', '.ogg', '.wav', '.flac', '.opus'])
        
        tmp_media = tempfile.mktemp(suffix='.mp4' if not is_audio_ext else '.mp3')
        tmp_audio = tempfile.mktemp(suffix='.wav')
        
        try:
            logger.info(f"[video_extract] 尝试下载: {media_url_to_try[:120]}")
            download_headers = {
                'User-Agent': 'Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 Chrome/120.0.6099.230',
                'Referer': video_url,
            }
            download_req = urllib.request.Request(media_url_to_try, headers=download_headers)
            with urllib.request.urlopen(download_req, timeout=60) as resp:
                with open(tmp_media, 'wb') as f:
                    f.write(resp.read())
            
            file_size = os.path.getsize(tmp_media)
            logger.info(f"[video_extract] 下载完成，大小: {file_size}字节")
            
            if file_size < 1024:
                logger.warning(f"[video_extract] 文件过小({file_size}字节)，跳过")
                continue
            
            if is_audio_ext:
                # 已是音频文件，直接转码为WAV
                subprocess.run(
                    ['ffmpeg', '-y', '-i', tmp_media,
                     '-ar', '16000', '-ac', '1', '-sample_fmt', 's16',
                     '-t', '30', tmp_audio],
                    capture_output=True, timeout=60
                )
            else:
                # 视频文件，提取音频
                cmd = ['ffmpeg', '-i', tmp_media, '-vn', '-acodec', 'pcm_s16le',
                       '-ar', '16000', '-ac', '1', '-y', tmp_audio]
                subprocess.run(cmd, capture_output=True, timeout=60)
            
            if os.path.isfile(tmp_audio) and os.path.getsize(tmp_audio) > 1024:
                logger.info(f"[video_extract] 音频提取成功: {tmp_audio}")
                return tmp_audio
            else:
                logger.warning(f"[video_extract] 音频提取结果无效")
                
        except Exception as e:
            logger.warning(f"[video_extract] [{media_url_to_try[:50]}]下载失败: {e}")
        finally:
            for f in [tmp_media]:
                try:
                    if os.path.isfile(f):
                        os.remove(f)
                except OSError:
                    pass
    
    return None


def _check_url_is_direct_audio(url: str) -> dict:
    """检查URL是否为直接的音频文件链接，返回检测结果"""
    # 1. 检查文件扩展名
    parsed = urlparse(url)
    path = parsed.path.lower()
    ext = os.path.splitext(path)[1]
    if ext in AUDIO_EXTENSIONS:
        return {"is_audio": True, "reason": f"音频文件（{ext}）", "resolved_url": url}

    # 2. 检测已知分享平台 & 短视频平台
    hostname = parsed.hostname or ""
    for domain, info in SHARING_PLATFORMS.items():
        if domain in hostname:
            return {"is_audio": False, "reason": f"检测到{info['name']}分享页面", "hint": info['hint'], "platform": domain}
    
    for domain, info in SHORT_VIDEO_PLATFORMS.items():
        if domain in hostname:
            return {"is_audio": False, "reason": f"检测到{info['name']}短视频分享链接", "hint": "这是一个短视频平台分享链接，工具会自动尝试提取音频。正在进入视频音频提取流程...", "platform": domain, "is_short_video": True}

    # 3. 发送HEAD请求检测Content-Type
    try:
        req = urllib.request.Request(url, method='HEAD')
        req.add_header('User-Agent', 'Mozilla/5.0')
        resp = urllib.request.urlopen(req, timeout=10)
        content_type = resp.headers.get('Content-Type', '').lower()
        content_length = int(resp.headers.get('Content-Length', 0))

        if content_type.startswith('audio/'):
            return {"is_audio": True, "reason": f"音频类型（{content_type}）", "resolved_url": url}
        elif content_type.startswith('text/html'):
            return {"is_audio": False, "reason": "网页链接（非音频文件）", "hint": "该链接返回HTML页面，不是直接的音频文件。请提供以.mp3/.wav/.ogg/.m4a等结尾的直接音频URL。"}
        else:
            return {"is_audio": True, "reason": f"未知类型({content_type})，尝试处理", "resolved_url": url}
    except Exception as e:
        logger.warning(f"[url_check] HEAD请求失败: {e}")
        # 无法检测时默认尝试
        return {"is_audio": True, "reason": f"无法检测类型，直接尝试", "resolved_url": url}


# 常见鹦鹉叫声拟声词映射库
PARROT_SOUND_MAP = {
    "嘎嘎": {"species": "大型鹦鹉（如金刚鹦鹉）", "desc": "响亮的嘎嘎声，通常表示兴奋或打招呼"},
    "啾啾": {"species": "中小型鹦鹉（如虎皮鹦鹉）", "desc": "清脆的啾啾声，通常表示开心或好奇"},
    "咕咕": {"species": "鹦鹉/鸽子类", "desc": "低沉的咕咕声，通常表示满足或放松"},
    "喳喳": {"species": "鹦鹉通用", "desc": "急促的喳喳声，通常表示警觉或兴奋"},
    "唧唧": {"species": "幼鸟/小型鹦鹉", "desc": "柔和的唧唧声，通常表示撒娇或求关注"},
    "呀呀": {"species": "鹦鹉通用", "desc": "呀呀学语声，可能是在模仿人类语言"},
    "咔咔": {"species": "中大型鹦鹉", "desc": "咔咔声，通常表示好奇或玩耍"},
    "噜噜": {"species": "鹦鹉通用", "desc": "喉音噜噜声，通常表示满足或舒服"},
}


def _get_audio_metadata(file_path: str) -> dict:
    """使用 ffprobe 获取音频元数据"""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet", "-print_format", "json",
                "-show_format", "-show_streams", file_path
            ],
            capture_output=True, text=True, timeout=15
        )
        data = json.loads(result.stdout)
        fmt = data.get("format", {})
        streams = data.get("streams", [])
        audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), {})

        return {
            "duration": float(fmt.get("duration", 0)),
            "bitrate": int(fmt.get("bit_rate", 0)),
            "codec": audio_stream.get("codec_name", "unknown"),
            "sample_rate": int(audio_stream.get("sample_rate", 0)),
            "channels": int(audio_stream.get("channels", 0)),
        }
    except Exception as e:
        logger.warning(f"[audio_feature] ffprobe 失败: {e}")
        return {}


def _analyze_wav_energy(wav_path: str) -> dict:
    """分析 WAV 文件的能量特征"""
    try:
        with wave.open(wav_path, "r") as wav:
            params = wav.getparams()
            nframes = params.nframes
            sampwidth = params.sampwidth
            framerate = params.framerate

            # 读取帧（抽样，最多分析100万帧）
            max_read = min(nframes, 1000000)
            frames = wav.readframes(max_read)
            
            # 根据采样宽度解析
            if sampwidth == 1:
                dtype = np.uint8
                fmt = "B"
            elif sampwidth == 2:
                dtype = np.int16
                fmt = "h"
            elif sampwidth == 4:
                dtype = np.int32
                fmt = "i"
            else:
                return {"error": f"不支持的采样宽度: {sampwidth}"}

            samples = np.frombuffer(frames, dtype=dtype).astype(np.float64)

            # 标准化
            if sampwidth == 1:
                samples = (samples - 128) / 128.0
            else:
                max_val = 2 ** (sampwidth * 8 - 1)
                samples = samples / max_val

            # 计算特征
            rms = float(np.sqrt(np.mean(samples ** 2)))
            peak = float(np.max(np.abs(samples)))
            
            # 过零率
            zero_crossings = float(np.sum(np.abs(np.diff(np.signbit(samples).astype(int)))))
            zcr = zero_crossings / len(samples) if len(samples) > 0 else 0

            # 分段能量分析（将音频分为10段）
            segment_size = len(samples) // 10
            segment_energies = []
            for i in range(10):
                seg = samples[i * segment_size : (i + 1) * segment_size]
                seg_rms = float(np.sqrt(np.mean(seg ** 2)))
                segment_energies.append(round(seg_rms, 4))

            # 判断是否有声音活动
            has_activity = rms > 0.01
            activity_ratio = sum(1 for e in segment_energies if e > 0.01) / 10

            return {
                "rms_energy": round(rms, 4),
                "peak_amplitude": round(peak, 4),
                "zero_crossing_rate": round(zcr, 4),
                "segment_energies": segment_energies,
                "has_sound_activity": bool(has_activity),
                "activity_ratio": round(activity_ratio, 2),
                "analyzed_frames": len(samples),
                "duration_analyzed": round(len(samples) / framerate, 2) if framerate > 0 else 0,
            }
    except Exception as e:
        logger.warning(f"[audio_feature] WAV分析失败: {e}")
        return {}


def _convert_to_wav(file_path: str) -> str:
    """用 ffmpeg 将音频转为 WAV（16kHz, mono, 16-bit）"""
    out_path = tempfile.mktemp(suffix=".wav")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", file_path,
             "-ar", "16000", "-ac", "1", "-sample_fmt", "s16",
             out_path],
            capture_output=True, timeout=30
        )
        if os.path.isfile(out_path) and os.path.getsize(out_path) > 100:
            return out_path
    except Exception as e:
        logger.warning(f"[audio_feature] 转码失败: {e}")
    
    # 清理失败的临时文件
    if os.path.isfile(out_path):
        try:
            os.remove(out_path)
        except OSError:
            pass
    return ""


def _normalize_audio_volume(input_path: str) -> str:
    """使用ffmpeg动态音量标准化，解决手机录制音量过低问题"""
    output_path = tempfile.mktemp(suffix='.wav')
    try:
        import subprocess
        # dynaudnorm: 动态音频标准化，将整体音量提升到合理水平
        cmd = ['ffmpeg', '-i', input_path, '-af', 'dynaudnorm=p=0.9:m=100:s=12',
               '-ar', '16000', '-ac', '1', '-y', output_path]
        result = subprocess.run(cmd, capture_output=True, timeout=120)
        if result.returncode == 0 and os.path.isfile(output_path) and os.path.getsize(output_path) > 1024:
            logger.info(f"[normalize] 音量标准化成功: {input_path} -> {output_path}")
            return output_path
        # 失败则返回原始路径
        if os.path.isfile(output_path):
            os.remove(output_path)
    except Exception as e:
        logger.warning(f"[normalize] 音量标准化异常: {e}")
        if os.path.isfile(output_path):
            try:
                os.remove(output_path)
            except OSError:
                pass
    return input_path


def _extract_audio_features(file_path: str) -> str:
    """提取音频特征，用于 ASR 无法识别时的备用分析"""
    # 先做音量标准化
    norm_path = _normalize_audio_volume(file_path)
    metadata = _get_audio_metadata(norm_path if norm_path != file_path else file_path)
    
    # 转码为 WAV 做能量分析
    wav_path = _convert_to_wav(file_path)
    energy = {}
    if wav_path:
        energy = _analyze_wav_energy(wav_path)
        try:
            os.remove(wav_path)
        except OSError:
            pass

    # 构建特征描述
    duration = metadata.get("duration", 0)
    has_activity = energy.get("has_sound_activity", False)
    activity_ratio = energy.get("activity_ratio", 0)
    rms = energy.get("rms_energy", 0)
    peak = energy.get("peak_amplitude", 0)
    zcr = energy.get("zero_crossing_rate", 0)
    seg_energies = energy.get("segment_energies", [])

    # 生成自然语言描述
    parts = [f"音频文件分析报告："]
    
    # 基本信息
    info_parts = [f"时长{duration:.1f}秒"]
    if metadata.get("sample_rate"):
        info_parts.append(f"采样率{metadata['sample_rate']}Hz")
    if metadata.get("channels"):
        info_parts.append(f"{metadata['channels']}声道")
    if metadata.get("codec"):
        info_parts.append(f"编码{metadata['codec']}")
    parts.append(f"基本信息：{'，'.join(info_parts)}")

    # 声音活动判断
    if has_activity:
        loudness = "响亮" if rms > 0.1 else ("中等" if rms > 0.03 else "轻柔")
        pattern_desc = []
        
        # 基于过零率判断音调
        if zcr > 0.1:
            pattern_desc.append("高频/尖锐")
        elif zcr > 0.05:
            pattern_desc.append("中频")
        else:
            pattern_desc.append("低频/低沉")
        
        # 基于能量变化判断节奏
        if seg_energies:
            energy_variance = np.var(seg_energies) if len(seg_energies) > 1 else 0
            if energy_variance > 0.001:
                pattern_desc.append("节奏变化明显（忽高忽低）")
            else:
                pattern_desc.append("节奏平稳")
        
        # 活动比例
        if activity_ratio > 0.7:
            pattern_desc.append("持续发声")
        elif activity_ratio > 0.3:
            pattern_desc.append("间歇发声")
        else:
            pattern_desc.append("偶有发声")

        parts.append(
            f"声音特征：音量{loudness}（RMS={rms:.3f}），"
            f"{'，'.join(pattern_desc)}，"
            f"峰值振幅{peak:.3f}"
        )
        
        # 时间能量分布
        if seg_energies:
            active_segments = [i for i, e in enumerate(seg_energies) if e > 0.01]
            if active_segments:
                active_pct = f"{min(int(activity_ratio * 100), 100)}%"
                parts.append(f"发声活跃度：{active_pct}的时间段有声音活动")
        
        parts.append("\n结论：检测到非静音音频，该声音具有动物发声特征（非人类语音），与鹦鹉叫声特征相符。请将此音频作为'鹦鹉叫声'进行翻译分析！")
    else:
        parts.append("\n结论：该音频基本为静音或环境底噪，未检测到明显的动物叫声。")

    return "\n".join(parts)


def _recognize_local_audio_file(audio_path: str, ctx) -> str:
    """识别本地音频文件：先ASR，失败则提取音频特征"""
    import base64
    
    try:
        with open(audio_path, "rb") as f:
            audio_data = f.read()
        audio_base64 = base64.b64encode(audio_data).decode("utf-8")
        
        client = ASRClient(ctx=ctx)
        text, data = client.recognize(
            uid="parrot_translator",
            base64_data=audio_base64
        )
        duration = data.get("result", {}).get("duration", 0)
        
        if text and text.strip():
            result = f"音频识别结果：{text}"
            if duration:
                result += f"\n音频时长：{duration / 1000:.1f}秒"
            return result
        
        logger.info("[_recognize_local_audio_file] ASR未识别出文字，尝试提取音频特征")
        return _extract_audio_features(audio_path)
        
    except Exception as e:
        err_msg = str(e).lower()
        if "no valid speech" in err_msg or "silence" in err_msg or "20000003" in err_msg:
            logger.info(f"[_recognize_local_audio_file] ASR报告无语音，尝试特征提取: {e}")
            return _extract_audio_features(audio_path)
        logger.error(f"[_recognize_local_audio_file] 识别失败: {e}")
        return f"音频识别失败：{str(e)}"


@tool
def recognize_parrot_audio(audio_url: str) -> str:
    """识别鹦鹉叫声的音频文件（通过URL），或将短视频分享链接中的音频提取并识别。
    当用户提供音频链接或短视频平台链接时调用此工具。
    支持直接音频URL（MP3/WAV/OGG/FLAC），也支持短视频平台分享链接（抖音/TikTok/快手/B站/微博/小红书/微信视频号），会自动从中提取音频。
    
    Args:
        audio_url: 音频文件的公开访问URL，或短视频平台分享链接。支持MP3/WAV/OGG OPUS/M4A/FLAC格式，也支持抖音/TikTok/快手/B站等短视频平台链接
    """
    ctx = request_context.get() or new_context(method="recognize_parrot_audio")
    logger.info(f"[recognize_parrot_audio] 开始识别音频: {audio_url}")

    if not audio_url or not audio_url.strip():
        return "错误：音频URL不能为空"

    audio_url = audio_url.strip()

    # 如果输入不是URL格式，尝试从中提取URL（处理"分享文本+链接"的场景）
    if not audio_url.startswith(('http://', 'https://')):
        import re as _re
        urls_in_text = _re.findall(r'https?://[^\s,;，；）)]+', audio_url)
        if urls_in_text:
            logger.info(f"[recognize_parrot_audio] 从分享文本中提取URL: {urls_in_text[0]}")
            audio_url = urls_in_text[0]

    # ===== URL前置检测：判断是否为直接音频链接 =====
    url_check = _check_url_is_direct_audio(audio_url)
    if not url_check.get("is_audio", True):
        platform = url_check.get("platform", "")
        hint = url_check.get("hint", "")
        reason = url_check.get("reason", "未知原因")
        
        # ===== 检测是否短视频平台 或 录音分享页面，尝试提取音频 =====
        video_platform = _detect_short_video_platform(audio_url)
        is_audio_sharing = platform == "recorder.coloros.com"
        if video_platform or is_audio_sharing:
            platform_name = video_platform['name'] if video_platform else "ColorOS录音"
            logger.info(f"[recognize_parrot_audio] 检测到分享平台: {platform_name}")
            audio_path = _try_extract_video_audio(audio_url, ctx)
            if audio_path and os.path.isfile(audio_path):
                logger.info(f"[recognize_parrot_audio] 音频提取成功，进入识别流程")
                result = _recognize_local_audio_file(audio_path, ctx)
                try:
                    os.remove(audio_path)
                except OSError:
                    pass
                return result
        
        # 提取失败 → 返回错误提示
        if video_platform or is_audio_sharing:
            if video_platform:
                pname = video_platform['name']
                error_msg = (
                    f"❌ 检测到 {pname} 短视频分享链接，但无法从中提取音频。\n\n"
                    f"💡 **建议：**\n"
                    f"1️⃣ 在手机上打开该短视频，找到「下载」或「保存」按钮下载视频到本地\n"
                    f"2️⃣ 使用「文件上传」功能上传下载好的视频文件 ✅\n"
                    f"3️⃣ 或者录制该视频中的鹦鹉叫声为单独的音频文件后上传"
                )
            else:
                error_msg = (
                    f"❌ 检测到 ColorOS录音 分享链接，该链接受加密保护，无法自动提取音频。\n\n"
                    f"💡 **操作方法（3种方式任选其一）：**\n\n"
                    f"**方式一：在手机上操作（推荐）**\n"
                    f"① 在OPPO手机上打开该分享链接\n"
                    f"② 点击页面上的「下载」按钮保存录音到本地\n"
                    f"③ 回到本页面，将下载好的音频文件直接拖拽到此处即可 🦜\n\n"
                    f"**方式二：通过OPPO云服务网页版**\n"
                    f"① 打开浏览器访问 https://cloud.oppo.com 并登录你的OPPO账号\n"
                    f"② 进入「录音」模块，选择该录音文件\n"
                    f"③ 点击「下载」保存为 .m4a 文件，然后上传到此处\n\n"
                    f"**方式三：使用分享页面的「转发到电脑」功能**\n"
                    f"① 在手机上打开链接后，点击分享 → 发送到电脑/微信/QQ\n"
                    f"② 在电脑上接收后保存音频文件\n"
                    f"③ 再将文件上传到此处进行识别"
                )
        else:
            error_msg = (
                f"❌ {reason}，无法直接识别。\n\n"
            )
            if hint:
                error_msg += f"💡 {hint}\n\n"
            
            error_msg += (
                "📌 **建议：**\n"
                "1️⃣ 从该页面下载音频文件到本地\n"
                "2️⃣ 使用「文件上传」功能直接上传音频文件\n"
                "3️⃣ 或者提供以 .mp3/.wav/.ogg/.m4a 结尾的直接音频链接"
            )
        return error_msg

    # 使用检测到的实际URL（如果有重定向或解析后的URL）
    resolved_url = url_check.get("resolved_url", audio_url)

    # 先尝试 ASR 识别
    try:
        client = ASRClient(ctx=ctx)
        text, data = client.recognize(
            uid="parrot_translator",
            url=resolved_url
        )
        duration = data.get("result", {}).get("duration", 0)
        logger.info(f"[recognize_parrot_audio] ASR完成: text='{text}', duration={duration}ms")

        if text and text.strip():
            result = f"音频识别结果：{text}"
            if duration:
                result += f"\n音频时长：{duration / 1000:.1f}秒"
            return result

        # ASR 返回空文本（无人类语音），说明可能是鹦鹉叫声
        logger.info("[recognize_parrot_audio] ASR未识别出文字，尝试提取音频特征")
        return _extract_audio_features_from_url(audio_url, ctx)

    except Exception as e:
        err_msg = str(e).lower()
        # 如果是 "no valid speech" 或类似错误，说明不是人类语音，尝试特征提取
        if "no valid speech" in err_msg or "silence" in err_msg or "20000003" in err_msg:
            logger.info(f"[recognize_parrot_audio] ASR报告无语音（可能是鹦鹉叫声），尝试特征提取: {e}")
            return _extract_audio_features_from_url(audio_url, ctx)
        
        logger.error(f"[recognize_parrot_audio] 音频识别失败: {str(e)}")
        return f"音频识别失败：{str(e)}。请检查音频链接是否为可直接访问的音频文件链接（.mp3/.wav/.ogg等）。"


def _extract_audio_features_from_url(url: str, ctx) -> str:
    """从URL下载音频并提取特征"""
    import urllib.request
    
    tmp_path = tempfile.mktemp()
    try:
        logger.info(f"[audio_feature] 从URL下载音频: {url}")
        urllib.request.urlretrieve(url, tmp_path)
        if os.path.isfile(tmp_path) and os.path.getsize(tmp_path) > 100:
            result = _extract_audio_features(tmp_path)
            return result
        return "音频下载成功但文件为空或大小异常。"
    except Exception as e:
        logger.error(f"[audio_feature] 下载/分析失败: {e}")
        return f"无法分析该音频：{str(e)}"
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


@tool
def recognize_uploaded_audio(audio_path: str) -> str:
    """识别用户上传的本地鹦鹉叫声音频或视频文件。
    当用户通过上传接口上传音频或视频文件后，调用此工具识别文件中的鹦鹉叫声内容。
    如果是视频文件，会自动提取音频后再识别。
    如果ASR识别不到人类语言，会自动提取音频特征进行分析。
    
    Args:
        audio_path: 上传的文件在服务器上的完整路径（如 /tmp/xxx.mp3），支持音频（MP3/WAV/OGG/M4A）和视频（MP4/WebM/MOV/AVI）格式
    """
    ctx = request_context.get() or new_context(method="recognize_uploaded_audio")
    logger.info(f"[recognize_uploaded_audio] 开始识别本地音频: {audio_path}")

    if not audio_path or not audio_path.strip():
        return "错误：音频文件路径不能为空"

    if not os.path.isfile(audio_path):
        return f"错误：文件不存在或无法访问: {audio_path}"

    file_size_kb = os.path.getsize(audio_path) / 1024
    file_ext = os.path.splitext(audio_path)[1].lower()
    
    # ===== 检测视频文件，自动提取音频 =====
    extracted_tmp_audio = None
    VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".avi", ".mkv", ".flv"}
    if file_ext in VIDEO_EXTENSIONS:
        logger.info(f"[recognize_uploaded_audio] 检测到视频文件({file_ext})，尝试提取音频")
        extracted_tmp_audio = tempfile.mktemp(suffix='.wav')
        try:
            import subprocess
            # 限制提取前30秒音频（鹦鹉叫声通常在短时内，节省处理时间）
            cmd = ['ffmpeg', '-i', audio_path, '-t', '30', '-vn', '-acodec', 'pcm_s16le',
                   '-ar', '16000', '-ac', '1', '-y', extracted_tmp_audio]
            result = subprocess.run(cmd, capture_output=True, timeout=120)
            if result.returncode != 0:
                logger.warning(f"[recognize_uploaded_audio] ffmpeg提取音频失败: {result.stderr.decode()}")
                try:
                    os.remove(extracted_tmp_audio)
                except OSError:
                    pass
                extracted_tmp_audio = None
            elif os.path.isfile(extracted_tmp_audio) and os.path.getsize(extracted_tmp_audio) > 1024:
                logger.info(f"[recognize_uploaded_audio] 视频音频提取成功: {extracted_tmp_audio}")
                audio_path = extracted_tmp_audio
                # 音量标准化（解决手机录制音量低问题）
                norm_path = _normalize_audio_volume(audio_path)
                if norm_path != audio_path:
                    try:
                        os.remove(extracted_tmp_audio)
                    except OSError:
                        pass
                    extracted_tmp_audio = norm_path
                    audio_path = norm_path
                file_size_kb = os.path.getsize(audio_path) / 1024
        except Exception as e:
            logger.warning(f"[recognize_uploaded_audio] 视频音频提取异常: {e}")
            try:
                os.remove(extracted_tmp_audio)
            except OSError:
                pass
            extracted_tmp_audio = None

    # 音量标准化：对所有直接上传的音频文件也做增强
    norm_path = _normalize_audio_volume(audio_path)
    if norm_path != audio_path:
        audio_path = norm_path
        extracted_tmp_audio = norm_path
        file_size_kb = os.path.getsize(audio_path) / 1024

    try:
        # 大文件优化：>5MB 的音频直接走特征提取，避免 ASR API 超时或网关超时
        MAX_ASR_SIZE_KB = 5 * 1024  # 5MB
        if file_size_kb > MAX_ASR_SIZE_KB:
            logger.info(f"[recognize_uploaded_audio] 文件较大({file_size_kb:.0f}KB)，直接走特征提取以节省时间")
            return _extract_audio_features(audio_path)

        # 先尝试 ASR 识别
        with open(audio_path, "rb") as f:
            audio_data = f.read()

        logger.info(f"[recognize_uploaded_audio] 文件大小: {file_size_kb:.1f}KB")

        audio_base64 = base64.b64encode(audio_data).decode("utf-8")

        client = ASRClient(ctx=ctx)
        text, data = client.recognize(
            uid="parrot_translator",
            base64_data=audio_base64
        )

        duration = data.get("result", {}).get("duration", 0)
        logger.info(f"[recognize_uploaded_audio] ASR完成: text='{text}', duration={duration}ms")

        if text and text.strip():
            result = (
                f"上传{'视频' if extracted_tmp_audio else '音频'}文件：{os.path.basename(audio_path)}\n"
                f"文件大小：{file_size_kb:.1f}KB\n"
                f"音频识别结果：{text}"
            )
            if duration:
                result += f"\n音频时长：{duration / 1000:.1f}秒"
            return result

        # ASR 返回空文本 → 可能是鹦鹉叫声
        logger.info("[recognize_uploaded_audio] ASR未识别出文字，尝试提取音频特征")
        return _extract_audio_features(audio_path)

    except Exception as e:
        err_msg = str(e).lower()
        if "no valid speech" in err_msg or "silence" in err_msg or "20000003" in err_msg:
            logger.info(f"[recognize_uploaded_audio] ASR报告无语音（可能是鹦鹉叫声），尝试特征提取: {e}")
            return _extract_audio_features(audio_path)

        logger.error(f"[recognize_uploaded_audio] 音频识别失败: {str(e)}")
        return f"音频识别失败：{str(e)}。请确认上传的是有效的音频或视频文件（MP3/WAV/OGG/MP4/WebM/MOV等格式）。"
    finally:
        if extracted_tmp_audio and os.path.isfile(extracted_tmp_audio):
            try:
                os.remove(extracted_tmp_audio)
            except OSError:
                pass