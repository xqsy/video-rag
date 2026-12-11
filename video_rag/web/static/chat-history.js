export function chatTurnsFromItems(items, videoId = "") {
  const turns = [];
  let question = "";
  for (const item of items) {
    if (item.role === "user") question = item.content;
    if (item.role !== "assistant" || !question || !item.content) continue;
    turns.push({
      question,
      answer: {
        question, video_id: videoId, answer_text: item.content, cited_text: item.citedText || null,
        citations: item.citations || [], sources: item.sources || [], frames: item.frames || [],
      },
    });
    question = "";
  }
  return turns;
}

export function chatItemsFromTurns(turns) {
  return turns.flatMap(({ question, answer, collection }) => [
    { role: "user", content: question },
    {
      role: "assistant", content: answer.answer_text, citedText: answer.cited_text,
      videoId: answer.video_id, citations: answer.citations, sources: answer.sources, frames: answer.frames,
      collection,
    },
  ]);
}
