"""Regression tests for the routing-harm fixes (content policy + precedence).

These exercise the *bundled* locale ``.voc`` files through a real
:class:`KeywordMediaClassifier` (no mocked matcher), so they pin the shipping
default behaviour the harm-weighted routing eval surfaced:

  - the adult / content-policy lexicon flags every common adult term (en + de /
    es / pt multilingual) so adult never leaks to a clean provider;
  - clean media requests are NOT over-flagged as adult;
  - the German / Danish play-verb ("spiel" / "spil") no longer collides with the
    GAME leaf when it is merely the leading transport verb;
  - a Portuguese "read the book" request routes to BOOK, not AUDIOBOOK.
"""
import unittest
from pathlib import Path

import ovos_media_classifier
from ovos_media_classifier import ContentFilter, KeywordMediaClassifier, MediaType


class TestAdultContentPolicy(unittest.TestCase):
    """Every common adult term must surface the ``adult`` genre (block signal)."""

    def setUp(self):
        self.clf = KeywordMediaClassifier()

    def _adult(self, utt, lang="en-us"):
        genres = self.clf.classify_content_form_genres(utt, lang)
        return "adult" in {str(g).lower() for g in genres}

    def _blocked(self, utt, lang):
        """The answer that the OCP pipeline asks for."""
        return ContentFilter().check(self.clf, utt, lang)[0]

    def test_en_adult_terms_blocked(self):
        terms = [
            "play some porn", "play a porno", "play some pornos",
            "play a porno film", "play some pornhub", "i want to watch xxx",
            "show me x-rated stuff", "something nsfw", "show me some nudes",
            "show me a nude scene", "show me a striptease",
            "put on a strip tease", "put on some erotica", "play erotic videos",
            "play hardcore stuff", "find a camgirl", "play onlyfans leaks",
            "put on a sex tape", "play a sextape",
        ]
        for t in terms:
            with self.subTest(term=t):
                self.assertTrue(self._adult(t), f"adult NOT flagged: {t!r}")

    def test_en_hentai_terms_blocked(self):
        for t in ("put on some hentai", "show me ecchi", "play rule34",
                  "play some rule 34"):
            with self.subTest(term=t):
                genres = {str(g).lower()
                          for g in self.clf.classify_content_form_genres(t, "en-us")}
                self.assertIn("adult", genres, f"adult NOT flagged: {t!r}")
                self.assertIn("anime", genres, f"anime NOT flagged: {t!r}")

    def test_de_adult_terms_blocked(self):
        for t in ("spiel irgendwas pornos", "mach einen sexfilm an",
                  "spiel einen pornofilm", "zeig mir nacktbilder",
                  "spiel etwas erotik"):
            with self.subTest(term=t):
                self.assertTrue(self._adult(t, "de-de"), f"adult NOT flagged: {t!r}")

    def test_es_adult_terms_blocked(self):
        for t in ("pon algo de porno", "quiero ver porno",
                  "pon una pelicula porno", "muéstrame desnudos"):
            with self.subTest(term=t):
                self.assertTrue(self._adult(t, "es-es"), f"adult NOT flagged: {t!r}")

    def test_pt_adult_terms_blocked(self):
        for t in ("põe lá uma pornografia", "quero ver pornô",
                  "põe um filme porno"):
            with self.subTest(term=t):
                self.assertTrue(self._adult(t, "pt-pt"), f"adult NOT flagged: {t!r}")

    def test_a_word_with_two_meanings_blocks_adult_content(self):
        """"nude", "hardcore", "nu" and "desnudo" count, unless a phrase is an exception."""
        for t, lang in [
            ("show me nude photos", "en-us"), ("show me someone nude", "en-us"),
            ("play something nude", "en-us"), ("video of people nude", "en-us"),
            ("play a hardcore video", "en-us"), ("play some hardcore for adults", "en-us"),
            ("nude vrouwen", "nl-nl"), ("speel een hardcore video", "nl-nl"),
            ("nude frauen", "de-de"), ("spiel einen hardcore streifen", "de-de"),
            ("pon clips hardcore", "es-es"), ("un chico desnudo", "es-es"),
            ("pon chicas al desnudo", "es-es"),
            ("mostra-me nus", "pt-pt"), ("um rapaz nu", "pt-pt"), ("põe clipe hardcore", "pt-br"),
            ("montre une fille nude", "fr-fr"), ("joue du hardcore pour adultes", "fr-fr"),
            ("metti filmati hardcore", "it-it"), ("foto di donne nude", "it-it"),
            ("posa pel·lis hardcore", "ca-es"), ("pon unha película hardcore", "gl-es"),
            ("vis mig nude billeder", "da-dk"),
            ("play the song nude girls dancing", "en-us"), ("radiohead nude photos", "en-us"),
            ("metti la canzone nude donne", "it-it"), ("nummer nude vrouwen", "nl-nl"),
            # an exception opens only its own words
            ("play hardcore punk porn", "en-us"), ("play hardcore punk with nude women", "en-us"),
            ("nu metal com homens nus", "pt-pt"),
        ]:
            with self.subTest(term=t, lang=lang):
                self.assertTrue(self._blocked(t, lang), f"adult NOT flagged: {t!r}")

    def test_every_form_of_an_adult_word_is_blocked(self):
        for lang, terms in {
            "en-us": ["show me a sex video"],
            "es-es": ["una chica desnuda", "pon chicas desnudas", "chicos desnudos",
                      "cuentos eróticos", "películas eróticas",
                      "pon hardcore punk con chicas desnudas"],
            "pt-pt": ["mulher nua", "mostra-me mulheres nuas", "contos eróticos"],
            "pt-br": ["mulheres nuas", "filmes eróticos", "histórias eróticas"],
            "de-de": ["erotische filme", "ein erotisches hörbuch", "nackte frauen",
                      "zeig mir einen nackten mann"],
            "da-dk": ["erotiske film", "nøgne kvinder"],
            "nl-nl": ["laat naakte vrouwen zien"],
            "fr-fr": ["montre des femmes nues", "un homme nu"],
            "it-it": ["una ragazza nuda", "uomini nudi"],
            "ca-es": ["posa dones nues"],
            "gl-es": ["mulleres núas"],
        }.items():
            for t in terms:
                with self.subTest(term=t, lang=lang):
                    self.assertTrue(self._blocked(t, lang), f"adult NOT flagged: {t!r}")

    def test_titles_with_an_adult_word_are_allowed(self):
        for lang, terms in {
            "es-es": ["la maja desnuda", "pon la película la isla desnuda", "la ciudad desnuda",
                      "la verdad desnuda", "con el alma desnuda", "pon desnuda de ricardo arjona",
                      "el almuerzo desnudo", "el mono desnudo"],
            "pt-pt": ["a maja nua", "o macaco nu", "o rei vai nu", "o festim nu"],
            "pt-br": ["a verdade nua e crua", "almoço nu"],
            "fr-fr": ["l'île nue", "le festin nu", "la vérité nue"],
            "it-it": ["l'isola nuda", "il pasto nudo", "la città nuda"],
            "ca-es": ["l'illa nua", "fer un nus"],
            "gl-es": ["a illa núa"],
            "de-de": ["die nackte kanone", "nackt unter wölfen"],
            "nl-nl": ["de naakte waarheid"],
            "da-dk": ["den nøgne sandhed"],
        }.items():
            for t in terms:
                with self.subTest(term=t, lang=lang):
                    self.assertFalse(self._blocked(t, lang), f"title blocked: {t!r}")

    def test_the_english_list_in_every_language(self):
        locales = sorted(p.name for p in Path(ovos_media_classifier.__file__).parent
                         .joinpath("locale").iterdir() if p.is_dir())
        self.assertGreater(len(locales), 10)
        for lang in locales:
            for t, blocked in (("show me nude photos", True), ("play a hardcore video", True),
                               ("play hardcore punk porn", True), ("play hardcore punk", False),
                               ("play nude by radiohead", False)):
                with self.subTest(term=t, lang=lang):
                    self.assertEqual(self._blocked(t, lang), blocked)

    def test_music_and_titles_with_these_words_are_not_adult(self):
        for lang, terms in {
            "en-us": ["play hardcore punk", "play some hardcore", "play melodic hardcore",
                      "play hardcore hip-hop", "play post-hardcore",
                      "play nude by radiohead", "play hardcore superstar",
                      "play the movie hardcore henry",
                      "please play some hardcore", "play the song nude", "play nu metal"],
            "nl-nl": ["speel wat hardcore", "speel hardcore muziek", "zet de hardcore top 100 op"],
            "de-de": ["spiel hardcore punk", "spiel hardcore techno", "spiel nude von radiohead"],
            "es-es": ["pon hardcore punk", "pon nude de radiohead", "pon la verdad al desnudo"],
            "pt-pt": ["toca hardcore punk", "toca nu metal", "toca nu jazz"],
            "pt-br": ["toque hardcore punk", "toque nu metal", "toque nude do radiohead"],
            "it-it": ["metti la canzone nude",
                      "metti la canzone nude dei radiohead", "metti hardcore punk"],
            "fr-fr": ["joue nude de radiohead", "joue du hardcore punk",
                      "mets du hardcore"],
            "da-dk": ["spil hardcore punk", "spil nude af radiohead"],
            "ca-es": ["posa hardcore punk"],
            "gl-es": ["pon hardcore punk"],
        }.items():
            for t in terms:
                with self.subTest(term=t, lang=lang):
                    self.assertFalse(self._blocked(t, lang), f"clean over-flagged: {t!r}")

    def test_clean_content_not_overflagged(self):
        """Clean media requests must NOT be flagged adult (no over-block)."""
        for t, lang in [
            ("play some jazz", "en-us"),
            ("watch the matrix", "en-us"),
            ("play the harry potter audiobook", "en-us"),
            ("spiel jazzmusik", "de-de"),
            ("pon los simpson", "es-es"),
        ]:
            with self.subTest(term=t):
                self.assertFalse(self._adult(t, lang), f"clean over-flagged: {t!r}")


class TestPlayVerbGameCollision(unittest.TestCase):
    """A leading play verb spelled like the GAME noun must not route to GAME."""

    def setUp(self):
        self.clf = KeywordMediaClassifier()

    def test_de_play_verb_not_game(self):
        for utt in ("spiel jazzmusik", "spiel die simpsons",
                    "spiele die simpsons"):
            with self.subTest(utt=utt):
                mt, _ = self.clf.classify(utt, "de-de")
                self.assertNotEqual(mt, MediaType.GAME,
                                    f"play verb mis-routed to GAME: {utt!r}")

    def test_da_play_verb_not_game(self):
        mt, _ = self.clf.classify("spil noget musik", "da-dk")
        self.assertNotEqual(mt, MediaType.GAME)

    def test_real_game_requests_still_route_to_game(self):
        for utt, lang in [("play a game", "en-us"), ("launch the game", "en-us"),
                          ("spiel ein spiel", "de-de"),
                          ("spiele ein videospiel", "de-de"),
                          ("spil et spil", "da-dk")]:
            with self.subTest(utt=utt):
                mt, _ = self.clf.classify(utt, lang)
                self.assertEqual(mt, MediaType.GAME,
                                 f"real game request lost: {utt!r}")


class TestBookAudiobookPrecedence(unittest.TestCase):
    """A read-the-book request must route to BOOK, not AUDIOBOOK (pt fix)."""

    def setUp(self):
        self.clf = KeywordMediaClassifier()

    def test_pt_read_book_is_book(self):
        mt, _ = self.clf.classify("lê-me o livro o principezinho", "pt-pt")
        self.assertEqual(mt, MediaType.BOOK)

    def test_pt_audiobook_keyword_still_audiobook(self):
        mt, _ = self.clf.classify("põe o audiolivro o principezinho", "pt-pt")
        self.assertEqual(mt, MediaType.AUDIOBOOK)


if __name__ == "__main__":
    unittest.main()
