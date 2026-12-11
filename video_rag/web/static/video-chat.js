import { actionError, chatRequest, newLibraryRequestId } from "./api.js";
import { saveJson } from "./browser-storage.js";
import { chatItemsFromTurns, chatTurnsFromItems } from "./chat-history.js";
import { getDialogue, getSelectedVideo, state } from "./state.js";
import { elements, notify } from "./ui.js";

export function createVideoChatController(renderChat) {
  function getChatItems(key) {
    return state.videoChatItems.get(key) || [];
  }

  function videoChatUrl(videoId) {
    return `/api/videos/${encodeURIComponent(videoId)}/chat`;
  }

  function importVideoChat(videoId) {
    if (state.videoChatImports.has(videoId)) return state.videoChatImports.get(videoId);
    const items = state.legacyChats[videoId];
    if (!Array.isArray(items)) return;
    const turns = chatTurnsFromItems(items, videoId);
    if (!turns.length) return;
    const request = Promise.resolve()
      .then(() => chatRequest(`${videoChatUrl(videoId)}/import`, "POST", { turns }))
      .then(() => {
        delete state.legacyChats[videoId];
        persistLegacyChats();
      })
      .finally(() => state.videoChatImports.delete(videoId));
    state.videoChatImports.set(videoId, request);
    return request;
  }

  async function importVideoChats() {
    const results = await Promise.allSettled(
      state.videos.filter(({ video_id }) => Array.isArray(state.legacyChats[video_id]))
        .map(({ video_id }) => importVideoChat(video_id)),
    );
    if (results.some(({ status }) => status === "rejected")) {
      notify("Не удалось перенести часть переписки. Открой соответствующий чат, чтобы повторить.", true);
    }
  }

  async function loadSelectedVideoChat() {
    if (state.dialogueMode !== "single") return;
    const videoId = getSelectedVideo()?.video_id;
    if (!videoId || state.videoChatItems.has(videoId) || state.videoChatLoads.has(videoId)) return;
    if (state.chatError?.key === videoId) state.chatError = null;
    const request = Promise.resolve(importVideoChat(videoId))
      .then(() => chatRequest(videoChatUrl(videoId), "GET"));
    state.videoChatLoads.set(videoId, request);
    try {
      const turns = await request;
      if (state.videoChatLoads.get(videoId) === request) {
        state.videoChatItems.set(videoId, chatItemsFromTurns(turns));
      }
    } catch (error) {
      if (state.videoChatLoads.get(videoId) === request) {
        state.chatError = { key: videoId, message: actionError(error, "Не удалось загрузить переписку.") };
      }
    } finally {
      if (state.videoChatLoads.get(videoId) === request) {
        state.videoChatLoads.delete(videoId);
        if (state.dialogueMode === "single" && state.selectedVideoId === videoId) renderChat();
      }
    }
  }

  function persistLegacyChats() {
    saveJson("chatByVideo", state.legacyChats);
  }

  async function submitVideoQuestion() {
    const { key, ids } = getDialogue();
    const question = elements.questionInput.value.trim();
    const chatItems = state.videoChatItems.get(key);
    if (state.answerKey !== null || !ids.length || !question || !chatItems
      || state.videoChatChanges.has(key)) return;

    const previous = state.videoQuestionRetries.get(key);
    const requestId = previous?.question === question ? previous.requestId : newLibraryRequestId();
    state.videoQuestionRetries.set(key, { question, requestId });
    state.answerKey = key;
    state.chatError = null;
    chatItems.push({ role: "user", content: question });
    elements.questionInput.value = "";
    renderChat();

    try {
      const turn = await chatRequest(`${videoChatUrl(key)}/turns`, "POST", {
        question, request_id: requestId,
      });
      chatItems.splice(-1, 1, ...chatItemsFromTurns([turn]));
      state.videoQuestionRetries.delete(key);
    } catch (error) {
      chatItems.pop();
      if (error.status === 409) {
        state.videoChatItems.delete(key);
        state.videoQuestionRetries.delete(key);
        loadSelectedVideoChat();
      }
      state.chatError = { key, message: actionError(error, "Не удалось получить ответ. Попробуйте ещё раз.") };
      if (getDialogue().key === key && !elements.questionInput.value) elements.questionInput.value = question;
    } finally {
      state.answerKey = null;
      renderChat();
    }
  }

  async function clearChat() {
    const { key } = getDialogue();
    if (state.dialogueMode !== "single" || !state.videoChatItems.has(key)
      || state.answerKey === key || state.videoChatChanges.has(key)
      || !window.confirm("Очистить сообщения в этом чате?")) return;
    state.videoChatChanges.add(key);
    if (state.chatError?.key === key) state.chatError = null;
    renderChat();
    try {
      await chatRequest(videoChatUrl(key), "DELETE");
      if (state.videoChatItems.has(key)) state.videoChatItems.set(key, []);
      state.videoQuestionRetries.delete(key);
    } catch (error) {
      state.chatError = { key, message: actionError(error, "Не удалось очистить переписку.") };
    } finally {
      state.videoChatChanges.delete(key);
      if (getDialogue().key === key) {
        renderChat();
        if (!elements.questionInput.disabled) elements.questionInput.focus();
      }
    }
  }

  function removeVideoChat(videoId) {
    state.videoChatItems.delete(videoId);
    state.videoChatLoads.delete(videoId);
    state.videoQuestionRetries.delete(videoId);
    delete state.legacyChats[videoId];
    persistLegacyChats();
  }

  return { clearChat, getChatItems, importVideoChats, loadSelectedVideoChat, removeVideoChat, submitVideoQuestion };
}
