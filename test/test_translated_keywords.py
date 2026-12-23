"""Requests with the media words of each language reach their media type."""
import pytest
from mediavocab import AccessibilityKind, MediaType

from ovos_media_classifier import KeywordMediaClassifier, OCPDomain

REQUESTS = [
    ("fr-fr", "je veux lire une bande dessinée", MediaType.COMIC),
    ("gl-es", "le unha banda deseñada", MediaType.COMIC),
    ("it-it", "voglio leggere un fumetto", MediaType.COMIC),
    ("nl-nl", "ik wil een stripboek lezen", MediaType.COMIC),
    ("nl-nl", "ik wil een stripverhaal lezen", MediaType.COMIC),
    ("fr-fr", "je veux lire des bandes dessinées", MediaType.COMIC),
    ("it-it", "voglio leggere dei fumetti", MediaType.COMIC),
    ("nl-nl", "ik wil stripboeken lezen", MediaType.COMIC),
    ("nl-nl", "ik wil stripverhalen lezen", MediaType.COMIC),
    ("pt-br", "quero ler um quadrinho", MediaType.COMIC),
    ("pt-br", "quero ler quadrinhos", MediaType.COMIC),
    ("pt-pt", "quero ler banda desenhada", MediaType.COMIC),
    ("fr-fr", "mets des dessins animés", MediaType.EPISODIC_SERIES),
    ("fr-fr", "je veux regarder des séries", MediaType.EPISODIC_SERIES),
    ("fr-fr", "un long métrage", MediaType.MOVIE),
    ("fr-fr", "mets les actualités", MediaType.RADIO),
    ("fr-fr", "écouter réponse autonome du méridien sensoriel", MediaType.PROCEDURAL_AMBIENT),
    ("nl-nl", "speel een luisterboek", MediaType.AUDIOBOOK),
    ("nl-nl", "ik wil luisterboeken luisteren", MediaType.AUDIOBOOK),
    ("nl-nl", "kijk tekenfilms", MediaType.EPISODIC_SERIES),
    ("nl-nl", "zet een andere zender op", MediaType.TV),
]

# words with a second meaning outside media: a LED strip, a cinema as a place,
# information of any kind, a match
NOT_MEDIA = [
    ("nl-nl", "zet de led strip aan"),
    ("nl-nl", "wie won het spel gisteren"),
    ("nl-nl", "wat zijn de regels van het spel"),
    ("nl-nl", "hoe ziet het spel er uit"),
    ("fr-fr", "où est le cinéma le plus proche"),
    ("fr-fr", "donne-moi des infos sur Paris"),
]


@pytest.fixture(scope="module")
def classifier():
    return KeywordMediaClassifier()


@pytest.mark.parametrize("lang, request_text, expected", REQUESTS)
def test_request_reaches_its_media_type(classifier, lang, request_text, expected):
    assert classifier.classify(request_text, lang)[0] == expected
    assert classifier.classify_domain(request_text, lang)[0] == OCPDomain.OCP_PLAY


@pytest.mark.parametrize("lang, request_text", NOT_MEDIA)
def test_other_meaning_is_not_media(classifier, lang, request_text):
    assert classifier.classify_domain(request_text, lang)[0] == OCPDomain.NOT_OCP


@pytest.mark.xfail(strict=True, reason="OpenVoiceOS/ovos-media-classifier#104: "
                   "a media word alone makes a play request")
@pytest.mark.parametrize("lang, request_text", [
    ("nl-nl", "welke zender is dit"),
    ("nl-nl", "welk kanaal is dit"),
    ("nl-nl", "volgende zender"),
    ("fr-fr", "fais trois séries de pompes"),
    ("fr-fr", "fais une série de pompes"),
    ("pt-br", "pendura o quadrinho na parede"),
])
def test_a_media_word_alone_is_not_a_play_request(classifier, lang, request_text):
    assert classifier.classify_domain(request_text, lang)[0] != OCPDomain.OCP_PLAY


@pytest.mark.parametrize("lang, request_text", [
    ("fr-fr", "film avec audiodescription"),
    ("nl-nl", "film met audiobeschrijving"),
])
def test_audio_description_is_an_accessibility_signal(classifier, lang, request_text):
    assert AccessibilityKind.AUDIO_DESCRIPTION in classifier.classify_accessibility(request_text, lang)
