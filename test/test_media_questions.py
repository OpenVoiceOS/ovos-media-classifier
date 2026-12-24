"""A question about the media that plays is not a play request."""
import pytest
from mediavocab import MediaType

from ovos_media_classifier import KeywordMediaClassifier, OCPDomain
from ovos_media_classifier.intents import OCPControlIntent

QUESTIONS = [
    ("en-us", "what song is this"),
    ("en-us", "which channel is this"),
    ("en-us", "what radio station is this"),
    ("en-us", "which song is next"),
    ("ca-es", "quina cançó és aquesta"),
    ("da-dk", "hvilken sang er det her"),
    ("de-de", "welches Lied ist das"),
    ("es-es", "qué canción es esta"),
    ("es-es", "que emisora es esta"),
    ("fr-fr", "quelle chanson est-ce"),
    ("gl-es", "que canción é esta"),
    ("it-it", "che canzone è questa"),
    ("nl-nl", "welke zender is dit"),
    ("nl-nl", "welk kanaal is dit"),
    ("pt-br", "que música é essa"),
    ("pt-pt", "que música é esta"),
    # the verb of the question is also a play verb
    ("en-us", "what song is playing"),
    ("fr-fr", "quelle chanson joue"),
    ("de-de", "welches Lied spielt gerade"),
    ("pt-pt", "que música está a tocar"),
    # a verb of watching or hearing, about the present
    ("en-us", "what movie am i watching"),
    ("en-us", "what song am i listening to"),
    ("ca-es", "quina cançó estic escoltant"),
    ("de-de", "welches Lied höre ich"),
    ("es-es", "qué canción estoy escuchando"),
    ("fr-fr", "quelle chanson j'écoute"),
    ("it-it", "che canzone sto ascoltando"),
    ("pt-br", "que música estou ouvindo"),
    ("pt-pt", "que música estou a ouvir"),
    # a preposition before the question word
    ("en-us", "on which channel is the news"),
    ("nl-nl", "naar welke zender luister ik"),
    ("de-de", "auf welchem Kanal läuft das"),
    # the meaning of a word
    ("es-es", "qué significa fm"),
    ("es-es", "gira el dial del horno"),
    ("es-es", "cambia el dial del horno"),
]

# a play verb, a verb of watching or hearing, or a title that starts with a
# question word keeps the request
REQUESTS = [
    ("en-us", "play what a wonderful world", None),
    ("en-us", "which movies can i watch", MediaType.MOVIE),
    ("en-us", "what we do in the shadows series", MediaType.EPISODIC_SERIES),
    ("en-us", "the movie what women want", MediaType.MOVIE),
    ("en-us", "a movie", MediaType.MOVIE),
    ("fr-fr", "joue quelle chanson tu veux", None),
    ("nl-nl", "welke films kan ik kijken", MediaType.MOVIE),
    ("nl-nl", "zet een andere zender op", MediaType.TV),
    ("pt-pt", "toca que mulher é essa", None),
    ("pt-pt", "toca que música é essa", None),
    ("en-us", "play which song is it", None),
    ("fr-fr", "quel film je peux regarder", MediaType.MOVIE),
    ("es-es", "pon el dial 98.5", MediaType.RADIO),
    ("es-es", "cambia el dial a 98.5", MediaType.RADIO),
    ("es-es", "pon la siguiente canción de shakira", MediaType.MUSIC),
    ("es-es", "siguiente película de marvel", MediaType.MOVIE),
]


@pytest.fixture(scope="module")
def classifier():
    return KeywordMediaClassifier()


@pytest.mark.parametrize("lang, question", QUESTIONS)
def test_question_is_not_a_play_request(classifier, lang, question):
    assert classifier.classify_domain(question, lang)[0] == OCPDomain.NOT_OCP
    result = classifier.classify_full(question, lang)
    assert result.domain == OCPDomain.NOT_OCP
    assert result.media_type == MediaType.GENERIC


@pytest.mark.parametrize("lang, request_text, expected", REQUESTS)
def test_request_stays_a_play_request(classifier, lang, request_text, expected):
    assert classifier.classify_domain(request_text, lang)[0] == OCPDomain.OCP_PLAY
    if expected:
        assert classifier.classify_full(request_text, lang).media_type == expected


def test_question_about_adult_content_is_still_blocked(classifier):
    assert "adult" in classifier.classify_genres("which porn video is this", "en-us")


@pytest.mark.parametrize("utterance, action", [
    ("volgende zender", OCPControlIntent.NEXT),
    ("volgend kanaal", OCPControlIntent.NEXT),
    ("volgende liedje", OCPControlIntent.NEXT),
    ("vorige zender", OCPControlIntent.PREVIOUS),
    ("vorig kanaal", OCPControlIntent.PREVIOUS),
    ("skip", OCPControlIntent.NEXT),
    ("go back", OCPControlIntent.PREVIOUS),
])
def test_dutch_next_and_previous_are_controls(classifier, utterance, action):
    assert classifier.classify_domain(utterance, "nl-nl")[0] == OCPDomain.OCP_CONTROL
    assert classifier.classify_control(utterance, "nl-nl") == action


@pytest.mark.parametrize("request_text", [
    "speel de volgende film",
    "de volgende aflevering van de serie friends",
])
def test_dutch_next_with_a_title_stays_a_play_request(classifier, request_text):
    assert classifier.classify_domain(request_text, "nl-nl")[0] == OCPDomain.OCP_PLAY


@pytest.mark.parametrize("utterance", [
    "cambia de emisora", "siguiente emisora", "siguiente canción", "saltar canción", "next",
    "pon la siguiente canción", "siguiente película", "siguiente canción por favor",
    "siguiente canción de la lista", "pon la siguiente canción de la lista de reproducción",
    "siguiente canción de la playlist", "siguiente canción de la cola",
])
def test_spanish_next_is_a_control(classifier, utterance):
    assert classifier.classify_domain(utterance, "es-es")[0] == OCPDomain.OCP_CONTROL
    assert classifier.classify_control(utterance, "es-es") == OCPControlIntent.NEXT
