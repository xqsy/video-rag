import { elements, showText, videoFilters } from "./ui.js";

export function canWatchVideo(video) {
  return Boolean(video && (video.status === "indexed" || video.youtube_id));
}

export function selectedValues(list) {
  return Array.from(list.querySelectorAll("input:checked"), (input) => input.value);
}

export function normalizeVideoTitle(title) {
  return title.normalize("NFKC").toLowerCase().replaceAll("ё", "е");
}

export function filterVideoList(list) {
  const search = videoFilters.get(list);
  const query = normalizeVideoTitle(search.value.trim());
  let matches = 0;
  for (const row of list.children) {
    const visible = normalizeVideoTitle(row.dataset.videoTitle).includes(query);
    row.classList.toggle("hidden", !visible);
    if (visible) matches++;
  }
  search.disabled = !list.children.length;
  const noResults = query && list.children.length && !matches ? "Видео с таким названием не найдено." : "";
  showText(document.getElementById(`${list.id}-no-results`), noResults);
}

export function videoPreview(video) {
  const preview = elements.videoPreviewTemplate.content.firstElementChild.cloneNode(true);
  if (video.youtube_id || !/\.(wav|mp3|m4a)$/i.test(video.title)) {
    const image = preview.querySelector("img");
    image.addEventListener("load", () => image.classList.add("loaded"));
    image.src = `/api/videos/${encodeURIComponent(video.video_id)}/preview?v=${video.processing_revision ?? 0}`;
  }
  return preview;
}

export function renderVideoChoices(list, videos, selected) {
  const active = list.contains(document.activeElement) ? document.activeElement.value : null;
  const scroll = list.scrollTop;
  const choices = videos.map((video) => {
    const label = document.createElement("label");
    label.className = "inline-choice";
    label.dataset.videoTitle = video.title;
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = video.video_id;
    input.checked = selected.includes(video.video_id);
    const title = document.createElement("span");
    title.textContent = video.title;
    label.append(input, title);
    return label;
  });
  list.replaceChildren(...choices);
  if (!videos.length) list.textContent = "Пока нет доступных видео.";
  filterVideoList(list);
  list.scrollTop = scroll;
  if (active) Array.from(list.querySelectorAll("input")).find((input) => input.value === active)?.focus({ preventScroll: true });
}
