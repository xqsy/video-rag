export async function apiJson(url, options = {}) {
  const response = await fetch(url, options);
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await response.json() : null;
  if (!response.ok) {
    const error = new Error(typeof data?.detail === "string" ? data.detail : "");
    error.status = response.status;
    throw error;
  }
  return data;
}

export function actionError(error, fallback) {
  if (error.status === 415 && error.message) return error.message;
  const guidance = {
    "Файл пустой.": "Файл пустой. Выберите другой файл.",
    "Видео не найдено.": "Этого видео больше нет в библиотеке.",
    "Введите ссылку на отдельный ролик YouTube.": "Вставьте ссылку на отдельное видео YouTube.",
    "Введите код языка, например pl, или оставьте поле пустым.": "Проверьте код языка или оставьте поле пустым.",
    "Видео уже в очереди или обрабатывается.": "Видео уже обрабатывается. Подождите немного.",
    "Дождитесь окончания обработки видео.": "Дождитесь окончания обработки видео.",
    "В области диалога пока нет готовых видео.": "Выберите готовое видео и задайте вопрос снова.",
    "Некоторые видео отсутствуют в библиотеке.": "Некоторые видео удалены. Проверьте состав подборки.",
  };
  return error.status >= 400 && error.status < 500 && Object.hasOwn(guidance, error.message)
    ? guidance[error.message] : fallback;
}

export function newLibraryRequestId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

export function chatProfile() {
  let profile = localStorage.getItem("libraryChatImportKey");
  if (!profile) {
    profile = newLibraryRequestId();
    localStorage.setItem("libraryChatImportKey", profile);
  }
  return profile;
}

export function chatRequest(url, method, data) {
  return apiJson(url, {
    method,
    headers: { "Content-Type": "application/json", "X-Video-Chat-Profile": chatProfile() },
    body: JSON.stringify(data),
  });
}
