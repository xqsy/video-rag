let youtubeApi = null;

function loadYouTubeApi() {
  if (!youtubeApi) {
    youtubeApi = new Promise((resolve, reject) => {
      window.onYouTubeIframeAPIReady = () => resolve(window.YT);
      const script = document.createElement("script");
      script.src = "https://www.youtube.com/iframe_api";
      script.onerror = () => {
        script.remove();
        youtubeApi = null;
        reject(new Error("Не удалось загрузить плеер YouTube."));
      };
      document.head.appendChild(script);
    });
  }
  return youtubeApi;
}

export function renderVideoPlayer(video, player) {
  const id = video?.youtube_id;
  const { file, youtube, link } = player;
  youtube.classList.toggle("hidden", !id);
  link.classList.toggle("hidden", !id);
  file.classList.toggle("hidden", !video || Boolean(id));
  const src = video && !id ? `/api/videos/${encodeURIComponent(video.video_id)}/file` : "";
  if (src !== (file.getAttribute("src") || "")) {
    if (src) {
      file.src = src;
    } else {
      file.removeAttribute("src");
    }
    file.load();
  }
  if (player.session?.id === id) return;
  player.session?.player?.destroy();
  player.session = null;
  youtube.replaceChildren();
  if (!id) return;

  const session = { id, player: null, ready: false, pendingSeconds: null, autoplay: false };
  player.session = session;
  link.href = `https://www.youtube.com/watch?v=${encodeURIComponent(id)}`;
  loadYouTubeApi().then((api) => {
    if (player.session !== session) return;
    const mount = document.createElement("div");
    youtube.append(mount);
    session.player = new api.Player(mount, {
      videoId: id,
      playerVars: { origin: window.location.origin, playsinline: 1 },
      events: {
        onReady: () => {
          if (player.session !== session) return;
          session.ready = true;
          if (session.pendingSeconds !== null) seekYouTube(session, session.pendingSeconds);
          else if (session.autoplay) session.player.playVideo();
        },
        onError: () => {
          if (player.session === session) player.onError("Видео не воспроизводится здесь. Откройте его на YouTube.");
        },
      },
    });
  }).catch(() => {
    if (player.session === session) player.onError("Не удалось загрузить плеер. Откройте видео на YouTube.");
  });
}

export function pauseVideoPlayer(player) {
  player.file.pause();
  if (player.session) {
    player.session.autoplay = false;
    player.session.pendingSeconds = null;
    if (player.session.ready) player.session.player.pauseVideo();
  }
}

export function seekYouTube(session, seconds) {
  if (session.ready) {
    session.player.seekTo(seconds, true);
    session.player.playVideo();
  } else {
    session.pendingSeconds = seconds;
  }
}

export function formatDuration(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds)));
  const parts = [Math.floor((total % 3600) / 60), total % 60];
  if (total >= 3600) parts.unshift(Math.floor(total / 3600));
  return parts.map((value) => String(value).padStart(2, "0")).join(":");
}
