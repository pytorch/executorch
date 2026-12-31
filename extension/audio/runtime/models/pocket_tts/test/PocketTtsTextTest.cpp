/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/pocket_tts/PocketTtsText.h>
#include <executorch/extension/audio/runtime/models/pocket_tts/PocketTtsTextNormalizer.h>

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace executorch::extension::audio::pocket_tts {
namespace {

class PocketTtsTextTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* resources = std::getenv("TOKENIZER_RESOURCES");
    ASSERT_NE(resources, nullptr);
    std::random_device random;
    dir_ = std::filesystem::temp_directory_path() /
        ("pocket-tts-text-test-" + std::to_string(random()));
    ASSERT_TRUE(std::filesystem::create_directory(dir_));
    std::filesystem::copy_file(
        std::filesystem::path(resources) / "test_sentencepiece.model",
        dir_ / "tokenizer.model");
  }

  void TearDown() override {
    std::filesystem::remove_all(dir_);
  }

  std::vector<std::string> split(
      const std::string& language,
      const std::string& text,
      const TextNormalizer* normalizer) const {
    const AudioModelFiles files{
        {"pocket_tts", 24000}, dir_, AudioModelFiles::Format::kPte};
    return PocketTtsText(files, 12.5, language).split(text, normalizer);
  }

  std::filesystem::path dir_;
};

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST_F(PocketTtsTextTest, RecordsWhatTheModelReceives) {
  struct Case {
    std::string language, text;
    std::vector<std::string> received;
  };
  const std::vector<Case> cases{
      {"en",
       "She said “it’s 10:30” — then left…",
       {"She said \"it's 10:30\" — then left…"}},
      {"en",
       "read pages 10–12; it's 1,000 or 3.14",
       {"Read pages 10–12; it's 1,000 or 3.14."}},
      {"en", "Dr. Lee isn't in", {"Dr. Lee isn't in."}},
      {"en",
       "The old train climbed slowly through the hills, past the quiet farms "
       "and the frozen lake, over the long stone bridge, and into the small "
       "town where my grandmother had lived for almost seventy years, always "
       "waiting at the station in her blue coat, even in the deepest snow",
       {"The old train climbed slowly through the hills, past the "
        "quiet farms and the frozen lake, over the long stone "
        "bridge, and into the small town where my grandmother had "
        "lived for almost seventy years.",
        "Always waiting at the station in her blue coat, even in "
        "the deepest snow."}},
      {"fr",
       "Elle a dit « il est 10:30 » — puis partit…",
       {"Elle a dit il est 10,30 — puis partit…"}},
      {"fr",
       "lisez les pages 10–12 ; c'est 1 000 ou 3,14",
       {"Lisez les pages 10,12 , c'est 1 000 ou 3,14."}},
      {"fr", "Dr. Lenoir n'est pas là", {"Dr. Lenoir n'est pas là."}},
      {"fr",
       "Le vieux train montait lentement dans les collines, devant les fermes "
       "silencieuses, par-dessus le long pont de pierre, jusqu'à la petite "
       "ville où ma grand-mère avait vécu, toujours à attendre sur le quai dans "
       "son manteau bleu, même sous la neige",
       {"Le vieux train montait lentement dans les collines, "
        "devant les fermes silencieuses, par-dessus le long pont "
        "de pierre.",
        "Jusqu'à la petite ville où ma grand-mère avait vécu, "
        "toujours à attendre sur le quai dans son manteau bleu, "
        "même sous la neige."}},
      {"de",
       "Sie sagte „es ist 10:30“ — dann ging sie…",
       {"Sie sagte es ist 10:30 , dann ging sie…"}},
      {"de",
       "lies die Seiten 10–12; es sind 1.000 oder 3,14",
       {"Lies die Seiten 10,12, es sind 1.000 oder 3,14."}},
      {"de", "Dr. Klein ist nicht da", {"Dr. Klein ist nicht da."}},
      {"de",
       "Der alte Zug fuhr langsam durch die Hügel, vorbei an den stillen "
       "Höfen, über die lange Steinbrücke, bis in die kleine Stadt, in der "
       "meine Großmutter gelebt hatte, immer am Bahnsteig in ihrem blauen "
       "Mantel, sogar im tiefsten Schnee",
       {"Der alte Zug fuhr langsam durch die Hügel, vorbei an den "
        "stillen Höfen, über die lange Steinbrücke, bis in die "
        "kleine Stadt, in der meine Großmutter gelebt hatte.",
        "Immer am Bahnsteig in ihrem blauen Mantel, sogar im "
        "tiefsten Schnee."}},
      {"it",
       "Ha detto «sono le 10:30» — poi è uscita…",
       {"Ha detto sono le 10:30 — poi è uscita…"}},
      {"it",
       "leggi le pagine 10–12; sono 1.000 o 3,14",
       {"Leggi le pagine 10,12; sono 1.000 o 3,14."}},
      {"it", "Dr. Rossi non c'è", {"Dr. Rossi non c'è."}},
      {"it",
       "Il vecchio treno saliva piano tra le colline, davanti alle fattorie "
       "silenziose, sopra il lungo ponte di pietra, fino alla piccola città "
       "dove aveva vissuto mia nonna, sempre in attesa sul binario con il suo "
       "cappotto blu, anche sotto la neve",
       {"Il vecchio treno saliva piano tra le colline, davanti "
        "alle fattorie silenziose, sopra il lungo ponte di pietra, "
        "fino alla piccola città dove aveva vissuto mia nonna.",
        "Sempre in attesa sul binario con il suo cappotto blu, "
        "anche sotto la neve."}},
      {"pt",
       "Ela disse “são 10:30” — depois saiu…",
       {"Ela disse são 10:30 — depois saiu…"}},
      {"pt",
       "leia as páginas 10–12; são 1.000 ou 3,14",
       {"Leia as páginas 10,12; são 1.000 ou 3,14."}},
      {"pt", "Dr. Silva não está", {"Dr. Silva não está."}},
      {"pt",
       "O velho trem subia devagar pelas colinas, diante das fazendas "
       "silenciosas, sobre a longa ponte de pedra, até a pequena cidade onde "
       "minha avó tinha vivido, sempre à espera na estação com o seu casaco "
       "azul, mesmo debaixo de neve",
       {"O velho trem subia devagar pelas colinas, diante das "
        "fazendas silenciosas, sobre a longa ponte de pedra, até a "
        "pequena cidade onde minha avó tinha vivido.",
        "Sempre à espera na estação com o seu casaco azul, mesmo "
        "debaixo de neve."}},
      {"es",
       "Ella dijo “¡son las 10:30!” — y se fue…",
       {"Ella dijo son las 10:30! — y se fue…"}},
      {"es",
       "lee las páginas 10–12; son 1.000 o 3,14",
       {"Lee las páginas 10,12; son 1.000 o 3,14."}},
      {"es", "Dr. Ruiz no está", {"Dr. Ruiz no está."}},
      {"es",
       "El viejo tren subía despacio por las colinas, frente a las granjas "
       "silenciosas, sobre el largo puente de piedra, hasta el pequeño pueblo "
       "donde había vivido mi abuela, siempre esperando en el andén con su "
       "abrigo azul, incluso bajo la nieve",
       {"El viejo tren subía despacio por las colinas, frente a "
        "las granjas silenciosas, sobre el largo puente de piedra, "
        "hasta el pequeño pueblo donde había vivido mi abuela.",
        "Siempre esperando en el andén con su abrigo azul, incluso "
        "bajo la nieve."}}};
  const PocketTtsTextNormalizer normalizer;
  for (const auto& [language, text, received] : cases) {
    EXPECT_EQ(split(language, text, &normalizer), received)
        << language << ": " << text;
  }
}

TEST_F(PocketTtsTextTest, SplitsWithoutCleaningUp) {
  EXPECT_EQ(
      split("fr", "« déjà; oui »", nullptr),
      std::vector<std::string>{"« déjà; oui »"});
}

TEST_F(PocketTtsTextTest, SplitsQuotedAndEllipsisSentencesWithinTheTokenLimit) {
  const AudioModelFiles files{
      {"pocket_tts", 24000}, dir_, AudioModelFiles::Format::kPte};
  const PocketTtsText text(files, 12.5, "en");
  const PocketTtsTextNormalizer normalizer;

  std::string quoted, dots, ellipsis, clauses;
  for (int i = 0; i < 12; ++i) {
    quoted += "She said “hold on.” He asked “why?” They called “wait!” ";
    dots += "The train slowed down by the quiet river bend... ";
    ellipsis += "The train slowed down by the quiet river bend… ";
    clauses += "he said “keep walking,” ";
  }
  clauses += "and then stopped.";

  for (const auto& input : {quoted, dots, ellipsis, clauses}) {
    const auto chunks = text.chunks(input, &normalizer);
    EXPECT_GT(chunks.size(), 1u) << input;
    for (const auto& chunk : chunks) {
      EXPECT_LE(chunk.tokens.size(), 50u) << input;
    }
  }
  EXPECT_EQ(
      text.split("\"Why?\", he asked.", &normalizer),
      std::vector<std::string>{"\"Why?\", he asked."});
  EXPECT_EQ(
      text.split("He said \"Really?\"—then left.", &normalizer),
      std::vector<std::string>{"He said \"Really?\"—then left."});
  EXPECT_EQ(
      text.split("The U.S.-based firm grew.", &normalizer),
      std::vector<std::string>{"The U.S.-based firm grew."});
}

} // namespace
} // namespace executorch::extension::audio::pocket_tts
