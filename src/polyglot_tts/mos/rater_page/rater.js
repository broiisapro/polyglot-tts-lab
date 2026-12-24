/* Pure helpers for the blind rating page. The page makes no network calls. */
const PtlRater = (() => {
  function seedFromString(text) {
    let hash = 0x811c9dc5;
    for (let index = 0; index < text.length; index += 1) {
      hash ^= text.charCodeAt(index);
      hash = Math.imul(hash, 0x01000193) >>> 0;
    }
    return hash >>> 0;
  }

  function mulberry32(seed) {
    let state = seed >>> 0;
    return function () {
      state = (state + 0x6d2b79f5) | 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function shuffle(items, random) {
    const result = items.slice();
    for (let index = result.length - 1; index > 0; index -= 1) {
      const swap = Math.floor(random() * (index + 1));
      const value = result[index];
      result[index] = result[swap];
      result[swap] = value;
    }
    return result;
  }

  function shuffledItems(kitId, raterId, items) {
    const random = mulberry32(seedFromString(kitId + ":" + raterId));
    return shuffle(items, random);
  }

  function buildRatings(kit, raterId, native, headphones, scores) {
    const ratings = kit.items.map(function (item) {
      const score = scores[item.item_id];
      if (!Number.isInteger(score) || score < 1 || score > 5) {
        throw new Error("missing score for " + item.item_id);
      }
      return { item_id: item.item_id, score: score };
    });
    return {
      kit_id: kit.kit_id,
      rater_id: raterId,
      lang: kit.lang,
      native: native,
      headphones: headphones,
      ratings: ratings,
    };
  }

  // A short id nobody else is likely to have, so two files never clash.
  function randomRaterId(random) {
    const letters = "abcdefghjkmnpqrstuvwxyz23456789";
    let id = "r-";
    for (let index = 0; index < 6; index += 1) {
      id += letters[Math.floor(random() * letters.length)];
    }
    return id;
  }

  // Keeps letters and digits of every script, so names stay distinct.
  function ratingsFileName(raterId) {
    return "ratings_" + raterId.replace(/[^\p{L}\p{M}\p{N}_-]/gu, "_") + ".json";
  }

  // Progress stays in this browser. A browser that blocks storage still works.
  function read(storage, key) {
    try {
      return JSON.parse(storage.getItem(key));
    } catch (error) {
      return null;
    }
  }

  function loadProgress(storage, kitId, raterId) {
    return read(storage, "ptl-mos:" + kitId + ":" + raterId);
  }

  function loadLastRater(storage, kitId) {
    return read(storage, "ptl-mos:" + kitId);
  }

  function saveProgress(storage, kitId, session) {
    try {
      storage.setItem("ptl-mos:" + kitId + ":" + session.rater_id, JSON.stringify(session));
      storage.setItem("ptl-mos:" + kitId, JSON.stringify(session.rater_id));
    } catch (error) {
      // Scores are still held by the page itself.
    }
  }

  return {
    randomRaterId: randomRaterId,
    ratingsFileName: ratingsFileName,
    loadProgress: loadProgress,
    loadLastRater: loadLastRater,
    saveProgress: saveProgress,
    seedFromString: seedFromString,
    mulberry32: mulberry32,
    shuffle: shuffle,
    shuffledItems: shuffledItems,
    buildRatings: buildRatings,
  };
})();
