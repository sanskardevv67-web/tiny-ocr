TinyOCR — Design Specification

1. Product Identity

TinyOCR is a lightweight, locally running handwriting-recognition application with two independent neural-network models:

- Devanagari: Independent character-recognition model.
- Japanese Kana: Independent model supporting Hiragana and Katakana.

The design should feel like a real independent project made by a person: practical, slightly playful, tactile, and unpretentious.

Design philosophy: Handcrafted, not messy. Minimal, not sterile.

Avoid generic AI dashboard aesthetics.

2. Visual Direction

Create a restrained, editorial, handmade visual language inspired by:

- Independent web projects.
- Printed zines and notebook margins.
- Photocopied paper textures.
- Handwritten annotations.
- Imperfect editorial layouts.

DO

- Use charcoal, ink and warm paper-like surfaces.
- Use subtle grain or paper texture.
- Add thin, slightly irregular dividers.
- Use occasional hand-drawn underlines.
- Allow slightly uneven borders and offset labels.
- Use restrained script-specific colors.
- Maintain generous whitespace.

DON'T

- No purple gradient backgrounds.
- No glowing gradient blobs.
- No decorative imagery or illustrations.
- No flags, temples, mountains, cherry blossoms or mascots.
- No excessive glassmorphism or neon.
- No floating particles or parallax.
- No oversized slogans or unnecessary text.
- No generic AI-themed decorations.

Imperfections should be intentional accents, not usability problems.

3. Model Selection and Cultural Identity

The application has TWO independent models.

Devanagari

- Warm, restrained palette.
- Muted saffron, clay, warm cream and ink.
- Extremely subtle geometric patterns inspired by Indian textile and print motifs.
- Abstract patterns only.
- No literal cultural illustrations.

Japanese Kana

- Restrained ink, muted indigo, dusty rose and warm paper tones.
- Extremely subtle patterns inspired by traditional Japanese geometry and paper textures.
- Abstract patterns only.
- No literal Japanese scenery or illustrations.

Model Switching

- Devanagari and Japanese Kana must remain separate model selections.
- Switching changes the active model, character samples, model metadata and subtle accent styling.
- Maintain the same overall layout.
- Hiragana and Katakana are modes within the Japanese Kana model, NOT independent models.
- Never silently route input to the wrong model.

4. Main Interface

Keep the interface focused on character recognition.

Header

- TinyOCR wordmark.
- Small model status indicator.
- Optional compact theme control.

Model Selector

- Devanagari.
- Japanese Kana.

Drawing Workspace

- Large drawing canvas.
- Clear and undo controls.
- Image upload.
- Recognize button.

Prediction Panel

- Recognized character prominently displayed.
- Character name or reading when available.
- Actual model confidence.
- Top alternative predictions when supported.
- Minimal empty state before recognition.

Character Gallery

- Compact, scrollable character samples.
- Automatically update when changing models.
- Hiragana/Katakana filtering for Japanese Kana.

Model Information

- Architecture.
- Parameter count.
- Class count.
- Other actual model metadata.

Avoid unnecessary technical statistics on the main screen.

5. Responsive Design

Mobile

- Single-column layout.
- Model selector near the top.
- Drawing canvas before prediction panel.
- Comfortable touch controls.
- Horizontally scrollable character gallery.
- No cramped side-by-side panels.

Desktop

- Two-column workspace.
- Canvas on one side.
- Prediction panel on the other.
- Character gallery below.
- Compact navigation.

6. Animations and Transitions

Animations should be lightweight and almost invisible.

Interaction| Duration
Model switching| 150–200 ms
Accent color change| 150–200 ms
Character gallery| 150 ms
Prediction reveal| 120–180 ms
Button feedback| 80–120 ms
Background patterns| Static

Rules:

- No continuous decorative animations.
- Never animate the canvas while the user draws.
- Never block recognition during transitions.
- Respect prefers-reduced-motion.
- Avoid layout shifts.
- Optimize for mid-range Android phones.

7. Human Personality

Add occasional small details:

- Handwritten annotations.
- Playful empty-state messages.
- Rare internet-culture references.
- Tiny notes such as "it works (probably)."

Keep these details sparse.

Do not put memes inside important recognition results, error messages or controls.

8. Colors and Typography

Foundation

- Charcoal and ink backgrounds.
- Warm off-white surfaces.
- Muted gray secondary text.
- Muted saffron/clay accents for Devanagari.
- Muted indigo/dusty rose accents for Japanese Kana.

Avoid gradients.

Typography

- Readable sans-serif for interface text.
- Proper Devanagari and Japanese fonts.
- Handwritten or italic typography for occasional annotations only.
- Never sacrifice readability for aesthetics.

9. Accessibility

- Maintain readable contrast.
- Provide clear focus states.
- Use accessible button labels.
- Do not rely on color alone for model selection.
- Maintain comfortable touch targets.
- Provide useful error messages.
- Support reduced motion.

10. Technical Constraints

CRITICAL: Preserve the existing application functionality.

- Preserve both independent CNN models.
- Preserve model weights.
- Preserve preprocessing and inference logic.
- Preserve class mappings.
- Keep the application local-first and browser-based.
- Do not replace actual predictions with mock data.
- Never invent confidence, accuracy or performance statistics.
- Avoid heavy dependencies.
- Keep drawing responsive during inference.
- Ensure uploaded images use the correct preprocessing for the selected model.
- Do not assume both models share image dimensions, class counts or preprocessing.

11. Implementation Order

1. Inspect the existing application.
2. Identify both model-loading and inference paths.
3. Map existing UI components.
4. Implement the shared responsive layout.
5. Add Devanagari and Japanese Kana visual variants.
6. Add subtle transitions.
7. Implement reduced-motion support.
8. Test drawing, clearing, undo and uploading.
9. Test model switching and character selection.
10. Verify actual predictions from both models.
11. Test on Android and desktop.

Do not rewrite the entire application unnecessarily.

12. Acceptance Criteria

The redesign is successful when:

- It feels handcrafted and distinctive.
- It avoids generic AI-dashboard aesthetics.
- There are no purple gradients or flashy images.
- Devanagari and Japanese Kana have subtle, distinct identities.
- Both models remain technically independent.
- Hiragana and Katakana remain part of the Japanese Kana model.
- The drawing canvas remains the primary focus.
- Animations are subtle and lightweight.
- The application remains responsive on Android.
- All existing recognition functionality works.

---

FINAL DESIGN PRINCIPLE

The interface should have personality around the work, while the work itself — drawing and recognizing a character — stays simple and clear.

Make it feel human. Not artificially perfect.