import { frameImage } from "./chat-playback.js";
import { renderMarkdown, renderPlain } from "./markdown.js";
import { formatDuration } from "./player.js";
import { getDialogue, getSelectedVideo, state } from "./state.js";
import { elements, showText } from "./ui.js";

export function createChatView(
  { closeInlineMoment, linkTimecodes, sourceButton, timecodeButton, showVideo },
  { getChatItems, libraryChatItems, openLibraryCollection },
) {
  const modeButtons = document.querySelectorAll("[data-dialogue-mode]");

  const chatSubmit = elements.chatForm.querySelector("button");

  function renderCreatedCollection(collection) {
    const container = document.createElement("div");
    container.className = "chat-collection";
    const list = document.createElement("ul");
    for (const id of collection.video_ids) {
      const item = document.createElement("li");
      item.textContent = state.videos.find((video) => video.video_id === id)?.title || "Видео недоступно";
      list.append(item);
    }
    const button = document.createElement("button");
    button.type = "button";
    button.className = "secondary";
    button.textContent = "Открыть подборку";
    button.addEventListener("click", () => openLibraryCollection(collection.collection_id));
    container.append(list, button);
    return container;
  }

  function renderChat() {
    const single = state.dialogueMode === "single";
    const video = single ? getSelectedVideo() : null;
    const dialogue = getDialogue();
    const chatId = dialogue.chat?.chat_id;
    const chatItems = single ? getChatItems(dialogue.key) : libraryChatItems(chatId);
    const answering = single ? state.answerKey === dialogue.key : state.pendingLibraryQuestions.has(chatId);
    const ready = single ? (
      dialogue.ids.length > 0 && state.videoChatItems.has(dialogue.key)
      && !state.videoChatChanges.has(dialogue.key)
    )
      : state.libraryChatTurns.has(chatId) && !state.libraryChatChanges.has(chatId);
    const hasMessages = chatItems.length > 0;
    elements.workspaceGrid.classList.toggle("group-mode", !single);
    elements.viewer.classList.toggle("hidden", !single);
    elements.summaryPanel.classList.toggle("hidden", !single);
    elements.groupPanel.classList.toggle("hidden", single);
    modeButtons.forEach((button) => {
      button.setAttribute("aria-pressed", String((button.dataset.dialogueMode === "single") === single));
    });
    elements.chatTitle.textContent = single ? "Чат по видео" : (dialogue.chat?.title || "Чат с библиотекой");
    elements.libraryChatMenu.classList.toggle("hidden", single || !chatId);
    if (single || !chatId) elements.libraryChatMenu.open = false;
    elements.renameLibraryChat.disabled = state.libraryChatChanges.has(chatId);
    elements.deleteLibraryChat.disabled = state.libraryChatChanges.has(chatId);
    if (state.activeTab === "chat" && !state.previewVideoId) showVideo(video);
    if (single) renderVideoEmpty(video);
    elements.chatEmpty.classList.toggle("hidden", hasMessages);
    elements.chatMessages.classList.toggle("hidden", !hasMessages);
    elements.clearChat.classList.toggle("hidden", !single || !hasMessages);
    elements.clearChat.disabled = answering || state.videoChatChanges.has(dialogue.key);
    elements.questionInput.disabled = !ready;
    elements.questionInput.maxLength = single ? 4000 : 8000;
    elements.questionInput.placeholder = single ? "Спросите о содержании видео" : "Спроси о видео, конспекте или подборке";
    chatSubmit.disabled = !ready || (single ? state.answerKey !== null : answering);
    showText(elements.chatActivity, answering ? "Готовлю ответ…" : "");
    showText(elements.chatError, state.chatError?.key === dialogue.key ? state.chatError.message : "");

    if (!hasMessages) {
      closeInlineMoment();
      elements.chatMessages.replaceChildren();
      state.renderedDialogue = null;
      renderChatEmpty(video, dialogue);
      return;
    }

    const previous = state.renderedDialogue;
    const messages = elements.chatMessages;
    const signatures = chatItems.map((item) => JSON.stringify(item));
    const sameChat = previous?.key === dialogue.key;
    const follow = !sameChat || messages.scrollHeight - messages.clientHeight - messages.scrollTop < 50;
    let unchanged = 0;
    if (sameChat) {
      while (unchanged < signatures.length && signatures[unchanged] === previous.signatures[unchanged]) unchanged++;
    }
    while (messages.children.length > unchanged) {
      if (messages.lastElementChild.contains(elements.inlineMoment)) closeInlineMoment();
      messages.lastElementChild.remove();
    }
    chatItems.slice(unchanged).forEach((item) => {
      const fragment = elements.chatMessageTemplate.content.cloneNode(true);
      const root = fragment.querySelector(".message");
      const role = fragment.querySelector(".message-role");
      const content = fragment.querySelector(".message-content");
      root.classList.add(item.role);
      role.textContent = item.role === "user" ? "Вы" : "Ответ";
      if (item.role === "assistant") {
        const text = item.citedText || item.content;
        const body = text.replace(/\r?\n\r?\nТаймкоды: (?:\[(?:\d{2,}:)?\d{2}:\d{2}\][ \t]*)+$/, "");
        const sources = item.sources || [];
        const citations = body === text ? (item.citations || []) : [];
        const timecodeOptions = { videoId: video?.video_id || item.videoId, sources, bare: true };
        renderMarkdown(content, body);
        const linked = linkTimecodes(content, timecodeOptions);
        if (!linked && !item.citedText && (sources.length || citations.length)) {
          const moments = document.createElement("p");
          moments.append("Моменты в видео ");
          const buttons = sources.length ? sources.map(sourceButton)
            : citations.map((citation) => timecodeButton(citation, timecodeOptions.videoId));
          buttons.forEach((button) => moments.append(button, " "));
          content.append(moments);
        }
        if (item.collection) content.append(renderCreatedCollection(item.collection));
        for (const frame of item.frames || []) {
          const figure = document.createElement("figure");
          figure.className = "key-frame";
          const link = document.createElement("a");
          const image = frameImage(frame, frame.video_id);
          link.href = image.getAttribute("src");
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.append(image);
          const caption = document.createElement("figcaption");
          caption.append(timecodeButton(formatDuration(frame.seconds), frame.video_id));
          figure.append(link, caption);
          content.append(figure);
        }
      } else {
        renderPlain(content, item.content);
      }
      messages.append(fragment);
    });
    state.renderedDialogue = { key: dialogue.key, signatures };
    if (follow) messages.scrollTop = messages.scrollHeight;
  }

  function renderVideoEmpty(video) {
    elements.videoEmpty.classList.toggle("hidden", Boolean(video));
    if (video) return;
    const hasVideos = state.videos.length > 0;
    elements.videoEmptyTitle.textContent = hasVideos ? "Пока нет видео для просмотра" : "Добавьте первое видео";
    elements.videoEmptyText.textContent = hasVideos
      ? "Проверить, готовы ли записи, можно в библиотеке."
      : "Загрузите файл или вставьте ссылку на YouTube.";
    elements.videoEmpty.querySelector("[data-add-video]").classList.toggle("hidden", hasVideos);
    elements.videoEmpty.querySelector("[data-open-page]").classList.toggle("hidden", !hasVideos);
  }

  function renderChatEmpty(video, dialogue) {
    const single = state.dialogueMode === "single";
    const chatId = dialogue.chat?.chat_id;
    const canAsk = single ? (
      dialogue.ids.length > 0 && state.videoChatItems.has(dialogue.key)
      && !state.videoChatChanges.has(dialogue.key)
    ) : state.libraryChatTurns.has(chatId);
    elements.chatEmptyTitle.textContent = canAsk ? "О чём хотите узнать?" : (
      single ? "Задайте вопрос о видео" : "Чат с библиотекой"
    );
    if (canAsk) {
      elements.chatEmptyText.textContent = "Начните со своего вопроса или выберите один из примеров.";
    } else if (!single) {
      elements.chatEmptyText.textContent = state.libraryChatLoads.has(chatId) ? "Загружаю переписку…"
        : !chatId ? "Создай чат, чтобы искать по видео и собирать подборки."
        : "Открой чат ещё раз, чтобы загрузить переписку.";
    } else if (state.videoChatLoads.has(dialogue.key)) {
      elements.chatEmptyText.textContent = "Загружаю переписку…";
    } else if (dialogue.ids.length && !state.videoChatItems.has(dialogue.key)) {
      elements.chatEmptyText.textContent = "Открой чат ещё раз, чтобы загрузить переписку.";
    } else if (video?.status === "failed") {
      elements.chatEmptyText.textContent = "Повторите обработку видео в библиотеке, чтобы задать вопрос.";
    } else {
      elements.chatEmptyText.textContent = "Когда видео будет готово, здесь можно будет обсудить его содержание.";
    }

    elements.questionSuggestions.classList.toggle("hidden", !canAsk);
    const mode = state.dialogueMode;
    if (!canAsk || elements.questionSuggestions.dataset.mode === mode) return;
    elements.questionSuggestions.dataset.mode = mode;
    const examples = !single
      ? ["Какие подборки есть?", "В каком видео объясняют эту тему?", "Собери подборку по теме"]
      : ["О чём это видео?", "Какие моменты самые важные?"];
    elements.questionSuggestions.replaceChildren(...examples.map((question) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "secondary";
      button.textContent = question;
      button.addEventListener("click", () => {
        elements.questionInput.value = question;
        elements.questionInput.focus();
      });
      return button;
    }));
  }

  function fitChatPanel() {
    if (state.activeTab !== "chat") return;
    const top = elements.chatPanel.getBoundingClientRect().top + window.scrollY;
    const height = document.documentElement.clientHeight - top - 12;
    elements.chatPanel.style.setProperty("--chat-height", `${Math.floor(height)}px`);
  }

  function bindLayout() {
    window.addEventListener("resize", fitChatPanel);
    const chatLayout = new ResizeObserver(fitChatPanel);
    for (const section of [document.querySelector(".site-header"), elements.workspaceHeader, elements.viewer, elements.groupPanel]) {
      chatLayout.observe(section);
    }
  }

  return { bindLayout, renderChat };
}
