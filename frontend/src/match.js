// CS 6120 Final Project - Debate Arena
// Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)
//
// Find the part of a source passage that is closest in wording to a
// generated sentence, so the page can highlight it. This is a simple word
// overlap, used only as a reading aid: it shows where to look, it does not
// decide whether the sentence is supported (that is the detector's job).

const STOPWORDS = new Set(
  ("a an the and or but of to in on for with is are was were be been being it its this that " +
   "these those i you he she we they me my your our their not do does did have has had will " +
   "would can could should at by as from so if about what when how why which who there then " +
   "than just very really also think know like get got going").split(" ")
);

// Lower-case content words of a text.
function contentWords(text) {
  const words = text.toLowerCase().match(/[a-z0-9]+(?:'[a-z]+)?/g) || [];
  return words.filter((word) => word.length > 1 && !STOPWORDS.has(word));
}

// Split a passage into sentences, keeping their character offsets.
function passageSentences(passage) {
  const parts = [];
  const pattern = /[^.!?]+(?:[.!?]+["'”)]*|$)\s*/g;
  let match;
  while ((match = pattern.exec(passage)) !== null) {
    if (match[0].trim()) parts.push({ start: match.index, end: match.index + match[0].length });
    if (match[0].length === 0) pattern.lastIndex += 1;
  }
  return parts;
}

// Share of the sentence's content words that occur in the passage part.
function overlap(sentenceWords, partText) {
  const partWords = new Set(contentWords(partText));
  let shared = 0;
  for (const word of sentenceWords) if (partWords.has(word)) shared += 1;
  return { shared, share: sentenceWords.size ? shared / sentenceWords.size : 0 };
}

// Returns { start, end } offsets into the passage, or null if no part of
// the passage shares enough words with the sentence.
export function closestPassagePart(passage, sentence) {
  const sentenceWords = new Set(contentWords(sentence));
  const parts = passageSentences(passage);
  if (sentenceWords.size === 0 || parts.length === 0) return null;

  let best = null;
  const consider = (start, end, bonus) => {
    const score = overlap(sentenceWords, passage.slice(start, end));
    // A two-sentence window must be clearly better than one sentence.
    const value = score.share - bonus;
    if (score.shared >= 3 && score.share >= 0.35 && (!best || value > best.value)) {
      best = { start, end, value };
    }
  };
  parts.forEach((part, i) => {
    consider(part.start, part.end, 0);
    if (i + 1 < parts.length) consider(part.start, parts[i + 1].end, 0.15);
  });
  if (!best) return null;

  // Do not highlight trailing whitespace.
  let end = best.end;
  while (end > best.start && /\s/.test(passage[end - 1])) end -= 1;
  return { start: best.start, end };
}
