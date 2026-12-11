import { apiJson } from "./api.js";
import { frameImage, secondsForTimecode } from "./chat-playback.js";
import { renderMarkdown, renderPlain } from "./markdown.js";
import { formatDuration } from "./player.js";
import { getSelectedVideo, state } from "./state.js";
import { elements, notify, showText } from "./ui.js";

export function createSummaryPanel({ linkTimecodes, timecodeButton }, { processedVideoAction, refreshAfterMutation }) {
  function renderSummaryContent(data, videoId) {
    const target = elements.summaryContent;
    target.className = "summary-content";
    renderMarkdown(target, data.summary || "Конспект пуст.");
    linkTimecodes(target, { videoId });
    const moments = Array.from(target.querySelectorAll(".timecode"));
    for (const frame of data.frames || []) {
      const figure = document.createElement("figure");
      const caption = document.createElement("figcaption");
      const timecode = timecodeButton(formatDuration(frame.seconds), videoId);
      caption.append(timecode, ` ${frame.description || frame.excerpt || ""}`);
      figure.className = "key-frame";
      figure.append(frameImage(frame, videoId), caption);
      const anchor = moments.find((moment) => {
        const times = moment.textContent.match(/(?:\d{2,}:)?\d{2}:\d{2}/g).map(secondsForTimecode);
        return frame.seconds >= times[0] && frame.seconds <= (times[1] ?? times[0] + 1);
      }) || moments.find((moment) => {
        const start = secondsForTimecode(moment.textContent.match(/(?:\d{2,}:)?\d{2}:\d{2}/)[0]);
        return start >= frame.chunk_start && start <= frame.chunk_end;
      });
      const item = anchor?.closest("li, p");
      if (item?.matches("p")) item.after(figure);
      else (item || target).append(figure);
    }
  }

  function showSummaryText(text) {
    elements.summaryContent.className = "summary-content empty";
    renderPlain(elements.summaryContent, text);
  }

  async function renderSummary(feedback = "") {
    const request = ++state.summaryRequest;
    if (state.dialogueMode !== "single") return;
    const video = getSelectedVideo();
    const ready = video?.status === "indexed";
    const generating = state.summariesInProgress.has(video?.video_id) || video?.summary_status === "pending";
    elements.generateSummary.disabled = !ready || generating;
    elements.generateSummary.textContent = generating ? "Создаю конспект…" : "Создать конспект";
    elements.summaryFeedback.classList.toggle("error", Boolean(feedback));
    showText(elements.summaryFeedback, feedback);
    if (!ready) {
      showSummaryText(video?.status === "failed"
        ? "Повторите обработку видео в библиотеке."
        : (video ? "Создайте конспект, когда видео будет готово." : "Выберите видео, чтобы создать конспект."));
      return;
    }
    if (generating) {
      showSummaryText("Собираю основные моменты видео…");
      return;
    }
    showSummaryText("Загружаю конспект…");
    try {
      const data = await apiJson(`/api/videos/${encodeURIComponent(video.video_id)}/summary`);
      if (request !== state.summaryRequest) return;
      if (data.summary) {
        renderSummaryContent(data, video.video_id);
        elements.generateSummary.textContent = "Обновить конспект";
      } else if (video.summary_status === "failed") {
        showSummaryText("Автоматически создать конспект не удалось. Попробуйте создать его вручную.");
      } else {
        showSummaryText("Создайте конспект, чтобы сохранить основные моменты видео.");
      }
    } catch {
      if (request === state.summaryRequest) showSummaryText("Не удалось загрузить конспект. Попробуйте обновить страницу.");
    }
  }

  async function generateSummary() {
    const video = getSelectedVideo();
    if (video?.status !== "indexed" || video.summary_status === "pending" || state.summariesInProgress.has(video.video_id)) return;
    const id = video.video_id;
    state.summariesInProgress.add(id);
    state.summaryRequest++;
    elements.generateSummary.disabled = true;
    elements.generateSummary.textContent = "Создаю конспект…";
    elements.summaryFeedback.classList.remove("error");
    showText(elements.summaryFeedback, "Собираю основные моменты видео…");
    try {
      const data = await apiJson(`/api/videos/${encodeURIComponent(id)}/summary`, { method: "POST" });
      notify(video.summary_status === "ready" ? "Конспект обновлён" : "Конспект готов",
        false, video.title, processedVideoAction(id));
      await refreshAfterMutation();
      if (getSelectedVideo()?.video_id === id) {
        renderSummaryContent(data, id);
        elements.generateSummary.textContent = "Обновить конспект";
        showText(elements.summaryFeedback, "");
      }
    } catch {
      state.summariesInProgress.delete(id);
      if (getSelectedVideo()?.video_id === id) {
        renderSummary("Не удалось создать конспект. Попробуйте ещё раз.");
      }
    } finally {
      state.summariesInProgress.delete(id);
      if (getSelectedVideo()?.video_id === id) {
        const current = getSelectedVideo();
        elements.generateSummary.disabled = current.status !== "indexed" || current.summary_status === "pending";
      }
    }
  }

  return { renderSummary, generateSummary };
}
