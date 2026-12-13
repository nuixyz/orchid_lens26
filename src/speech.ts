// Turns a display name into something a speech engine can read sensibly.
//  "Cattleya walkeriana(Queen of orchid)"      -> "Cattleya walkeriana"
//  "Cattleya Varut Star Track x Thiti"          -> "Cattleya Varut Star Track cross Thiti"
export function speakableName(name: string): string {
  return name
    .replace(/\(.*?\)/g, ' ')
    .replace(/\s+x\s+/gi, ' cross ')
    .replace(/\s+/g, ' ')
    .trim();
}
