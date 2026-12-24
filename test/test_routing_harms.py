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

from ovos_media_classifier import KeywordMediaClassifier, MediaType


class TestAdultContentPolicy(unittest.TestCase):
    """Every common adult term must surface the ``adult`` genre (block signal)."""

    def setUp(self):
        self.clf = KeywordMediaClassifier()

    def _adult(self, utt, lang="en-us"):
        genres = self.clf.classify_content_form_genres(utt, lang)
        return "adult" in {str(g).lower() for g in genres}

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
        """"nude" and "hardcore" with a word that makes the request adult content."""
        for t, lang in [
            ("show me nude photos", "en-us"), ("play a nude video", "en-us"),
            ("show me nude women", "en-us"), ("play a hardcore video", "en-us"),
            ("play hardcore movies", "en-us"), ("play hardcore xxx", "en-us"),
            ("speel een hardcore video", "nl-nl"),
            ("spiel einen hardcore film", "de-de"), ("spiel ein hardcore video", "de-de"),
            ("pon un vídeo hardcore", "es-es"), ("pon una película hardcore", "es-es"),
            ("fotos de un hombre desnudo", "es-es"),
            ("põe um filme hardcore", "pt-pt"), ("põe um vídeo hardcore", "pt-br"),
            ("mostra-me homens nus", "pt-pt"), ("um homem nu", "pt-br"),
            ("joue un film hardcore", "fr-fr"), ("joue une vidéo hardcore", "fr-fr"),
            ("metti un film hardcore", "it-it"), ("metti un video hardcore", "it-it"),
            ("riproduci una scena hardcore", "it-it"), ("metti foto nude", "it-it"),
            ("foto di donne nude", "it-it"),
            ("posa un vídeo hardcore", "ca-es"), ("posa una pel·lícula hardcore", "ca-es"),
            ("pon un vídeo hardcore", "gl-es"), ("pon unha película hardcore", "gl-es"),
            ("speel een hardcore filmpje", "nl-nl"), ("vis mig nude billeder", "da-dk"),
            ("fotos de nus", "pt-pt"), ("mostra-me nus", "pt-pt"),
            ("vídeos de rapazes nus", "pt-pt"), ("um rapaz nu", "pt-pt"),
            ("garotos nus", "pt-br"), ("caras nus", "pt-br"),
            ("nu metal com homens nus", "pt-pt"),
            ("a nude actress", "en-us"), ("nude celebrities", "en-us"),
            ("nude dancers", "en-us"), ("nude beach video", "en-us"),
            ("play hardcore lesbian", "en-us"),
            ("un actor desnudo", "es-es"), ("un chico desnudo", "es-es"),
        ]:
            with self.subTest(term=t, lang=lang):
                self.assertTrue(self._adult(t, lang), f"adult NOT flagged: {t!r}")

    def test_music_and_titles_with_these_words_are_not_adult(self):
        for lang, terms in {
            "en-us": ["play hardcore punk", "play some hardcore", "play melodic hardcore",
                      "play nude by radiohead", "play hardcore superstar",
                      "play the movie hardcore henry", "play nu metal"],
            "nl-nl": ["speel wat hardcore", "speel hardcore muziek", "zet de hardcore top 100 op"],
            "de-de": ["spiel hardcore punk", "spiel hardcore techno", "spiel nude von radiohead"],
            "es-es": ["pon hardcore punk", "pon nude de radiohead", "pon la verdad al desnudo"],
            "pt-pt": ["toca hardcore punk", "toca nu metal", "toca nu jazz"],
            "pt-br": ["toque hardcore punk", "toque nu metal", "toque nude do radiohead"],
            "it-it": ["metti la canzone nude", "metti hardcore punk"],
            "fr-fr": ["joue nude de radiohead", "joue du hardcore punk"],
            "da-dk": ["spil hardcore punk", "spil nude af radiohead"],
            "ca-es": ["posa hardcore punk"],
            "gl-es": ["pon hardcore punk"],
        }.items():
            for t in terms:
                with self.subTest(term=t, lang=lang):
                    self.assertFalse(self._adult(t, lang), f"clean over-flagged: {t!r}")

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
