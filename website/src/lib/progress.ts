const KEY = 'xbotics-handbook-progress-v1';

export type ProgressState = {
  done: number[];
  starred: number[];
  routeId?: string;
};

const empty: ProgressState = { done: [], starred: [] };

export function loadProgress(): ProgressState {
  try {
    if (typeof localStorage === 'undefined') return { ...empty };
    const raw = localStorage.getItem(KEY);
    if (!raw) return { ...empty };
    const parsed = JSON.parse(raw) as ProgressState;
    return {
      done: Array.isArray(parsed.done) ? parsed.done : [],
      starred: Array.isArray(parsed.starred) ? parsed.starred : [],
      routeId: parsed.routeId,
    };
  } catch {
    return { ...empty };
  }
}

export function saveProgress(state: ProgressState): boolean {
  try {
    if (typeof localStorage === 'undefined') return false;
    localStorage.setItem(KEY, JSON.stringify(state));
    return true;
  } catch {
    return false;
  }
}

export function toggleId(list: number[], id: number): number[] {
  return list.includes(id) ? list.filter((x) => x !== id) : [...list, id].sort((a, b) => a - b);
}
