// Test cases for no-ticket-refs.yml (--test mode ignores `paths:`).

// ruleid: no-ticket-refs-in-code
// Classifies the agent response (see CHIK-342).
export const a = 1;

// ruleid: no-ticket-refs-in-code
/** Attach to the run that owns the chat (chik-342 `thread_busy`). */
export const b = 2;

// ruleid: no-ticket-refs-in-code
export const c = "CHIK-1";

// ruleid: no-ticket-refs-in-code
// Pause run until answered (WRKM-399).
export const w1 = 1;

// ruleid: no-ticket-refs-in-code
export const w2 = "wrkm-410";

// ruleid: no-ticket-refs-in-code
export const w3 = "WRKM-410_fix";

// ruleid: no-ticket-refs-in-code
export const w4 = "_WRKM-410";

// ruleid: no-ticket-refs-in-code
export const w5 = "test_wrkm-410_case";

// ok: no-ticket-refs-in-code
// Attach to the run that owns the chat when the thread is busy.
export const d = 3;

// ok: no-ticket-refs-in-code
export const CHIK_PREFIX = "CHIK-";

// ok: no-ticket-refs-in-code
export const WRKM_PREFIX = "WRKM-";

// ok: no-ticket-refs-in-code
export const NOT_A_KEY = "FOOWRKM-1";
