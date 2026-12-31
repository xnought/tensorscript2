// Single pass over the source so comments stay intact and markup is never re-tokenized.
const tokens = /\/\/[^\n]*|\/\*[\s\S]*?\*\/|@\w+|\b(?:0x[\da-f]+[iu]?|(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?[fiuh]?)\b|\.\d+(?:e[+-]?\d+)?[fh]?|[a-z_]\w*|[&<>]/gi;
const keywords = /^(?:alias|break|case|const|const_assert|continue|continuing|default|diagnostic|discard|else|enable|false|fn|for|if|let|loop|override|requires|return|struct|switch|true|var|while)$/;
const types = /^(?:array|atomic|bool|f16|f32|i32|u32|ptr|vec[234][fiuh]?|mat[234]x[234][fh]?|texture_\w+|sampler|sampler_comparison|storage|uniform|workgroup|private|read|write|read_write)$/;

function escapeText(text: string) {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

export function highlightWGSL(source: string): string {
  return source.replace(tokens, (token: string, offset: number) => {
    let kind: string;
    if (token.startsWith("/")) kind = "cmt";
    else if (token.startsWith("@")) kind = "attr";
    else if (/^[.0-9]/.test(token)) kind = "num";
    else if (keywords.test(token)) kind = "kw";
    else if (types.test(token)) kind = "type";
    else if (/^\w/.test(token) && source[offset + token.length] === "(") kind = "fn";
    else return escapeText(token);
    return `<span class="wg-${kind}">${escapeText(token)}</span>`;
  });
}

// Compiler IR uses semicolon comments and SSA names. Escape the original
// text once so punctuation in a comment can never turn into markup.
export function highlightIR(source: string): string {
  const irTokens = /;[^\n]*|[%@][\w.]+|\b[A-Za-z_]\w*(?:\.\w+)*|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b|[&<>]/g;
  return source.replace(irTokens, (token: string) => {
    let kind: string;
    if (token.startsWith(";")) kind = "cmt";
    else if (/^[@%]/.test(token)) kind = "attr";
    else if (/^\d/.test(token)) kind = "num";
    else if (types.test(token)) kind = "type";
    else if (/^[A-Z][A-Z_0-9]+(?:\.|$)/.test(token)) kind = "kw";
    else return escapeText(token);
    return `<span class="wg-${kind}">${escapeText(token)}</span>`;
  });
}
