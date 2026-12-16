#!/usr/bin/env python3
"""Generates tasks.jsonl for the Polish agent / tool-calling benchmark.

All tasks are original (written for this benchmark). Reference date: Thursday 2026-12-10.
Each task: id, category, messages (without the system prompt; the runner prepends it),
tools (OpenAI function schemas), expected (deterministic checks), reference (oracle trajectory
used only by the offline mock server / self-check).

Matcher language (see run_agent_bench.py: match()):
  literal -> eq (strings: casefold/whitespace-normalized)   {"text": s} casefold+diacritics-insensitive
  {"city": s} like text, also strips ", Polska"/", PL"      {"date": "YYYY-MM-DD"} {"time": "HH:MM"}
  {"datetime": "YYYY-MM-DDTHH:MM"}  {"num": x, "tol": t}  {"digits": s}  {"email": s}  {"bool": b}
  {"contains": [..]} {"contains_any": [..]} {"not_contains": [..]} {"regex": r}
  {"sql": {"all": [..], "any": [..]}} {"expr_value": x}  {"one_of": [m..]} {"all": [m..]}
  {"optional": m} (may be absent)  {"any": true}  {"len": n} {"num_list": [..]} {"num_set": [..]}
  {"text_set": [..]} {"has_number": x, "tol": t} (finds a Polish/English-formatted number in text)
  {"ask": true} (text is a clarifying question / request for data)
"""
import json, os, sys

REF_DATE = "2026-12-10"

# ---------------------------------------------------------------- tools
def fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}

S = lambda d, **kw: {"type": "string", "description": d, **kw}
N = lambda d, **kw: {"type": "number", "description": d, **kw}
I = lambda d, **kw: {"type": "integer", "description": d, **kw}

TOOLS = {
 "get_weather": fn("get_weather", "Get the weather forecast for a city on a given day.",
    {"city": S("City name in the nominative case, e.g. 'Kraków', 'Bielsko-Biała'."),
     "date": S("Day in ISO format YYYY-MM-DD. Defaults to today if omitted."),
     "units": S("Temperature units.", enum=["metric", "imperial"])}, ["city"]),
 "convert_currency": fn("convert_currency", "Convert an amount of money between currencies using the current exchange rate.",
    {"amount": N("Amount to convert, e.g. 1500 or 12.5."),
     "from_currency": S("ISO 4217 code of the source currency, e.g. 'EUR'."),
     "to_currency": S("ISO 4217 code of the target currency, e.g. 'PLN'.")}, ["amount", "from_currency", "to_currency"]),
 "calculator": fn("calculator", "Evaluate an arithmetic expression and return the numeric result.",
    {"expression": S("Arithmetic expression using + - * / ( ) and decimal points, e.g. '0.23*1500'.")}, ["expression"]),
 "search_web": fn("search_web", "Search the internet and return the top results (title, url, snippet).",
    {"query": S("Search query."), "num_results": I("Number of results (1-10).")}, ["query"]),
 "send_email": fn("send_email", "Send an e-mail to a single recipient.",
    {"to": S("Recipient e-mail address (exactly one address)."), "subject": S("Subject line."),
     "body": S("Message body (plain text).")}, ["to", "subject", "body"]),
 "get_contact": fn("get_contact", "Look up a person in the user's address book and return their contact details.",
    {"name": S("Full name or part of the name of the person.")}, ["name"]),
 "calendar_create_event": fn("calendar_create_event", "Create an event in the user's calendar.",
    {"title": S("Event title."), "start": S("Start date and time, ISO format YYYY-MM-DDTHH:MM (local time)."),
     "duration_minutes": I("Duration in minutes."), "location": S("Optional location."),
     "attendees": {"type": "array", "items": {"type": "string"}, "description": "Optional list of attendee e-mail addresses."}},
    ["title", "start", "duration_minutes"]),
 "calendar_list_events": fn("calendar_list_events", "List the user's calendar events on a given day.",
    {"date": S("Day in ISO format YYYY-MM-DD.")}, ["date"]),
 "set_reminder": fn("set_reminder", "Set a reminder that notifies the user at the given time.",
    {"text": S("What to remind about."), "datetime": S("When to remind, ISO format YYYY-MM-DDTHH:MM (local time).")},
    ["text", "datetime"]),
 "read_file": fn("read_file", "Read a text file and return its content.",
    {"path": S("Absolute path of the file.")}, ["path"]),
 "write_file": fn("write_file", "Write text to a file (creates or overwrites it).",
    {"path": S("Absolute path of the file."), "content": S("Full text content to write.")}, ["path", "content"]),
 "run_sql": fn("run_sql", "Run a read-only SQL query (PostgreSQL) on the shop database. Tables: "
    "orders(id int, customer_id int, amount_pln numeric, status text -- one of 'nowe','oplacone','wyslane','anulowane', created_at timestamp); "
    "customers(id int, name text, city text).",
    {"query": S("A single SQL SELECT statement.")}, ["query"]),
 "search_trains": fn("search_trains", "Search train connections between two Polish cities.",
    {"from_city": S("Departure city, nominative case, e.g. 'Gdańsk'."), "to_city": S("Arrival city, nominative case."),
     "date": S("Travel date YYYY-MM-DD."), "departure_after": S("Optional earliest departure time HH:MM.")},
    ["from_city", "to_city", "date"]),
 "search_flights": fn("search_flights", "Search one-way flights. Returns a list of flights with flight_id and price.",
    {"origin": S("Origin city name or IATA code."), "destination": S("Destination city name or IATA code."),
     "date": S("Departure date YYYY-MM-DD.")}, ["origin", "destination", "date"]),
 "book_flight": fn("book_flight", "Book a flight returned by search_flights.",
    {"flight_id": S("flight_id from search_flights."), "passengers": I("Number of passengers.")}, ["flight_id", "passengers"]),
 "book_restaurant": fn("book_restaurant", "Book a table in a restaurant.",
    {"restaurant_name": S("Name of the restaurant."), "date": S("Date YYYY-MM-DD."), "time": S("Time HH:MM."),
     "people": I("Number of people.")}, ["restaurant_name", "date", "time", "people"]),
}
SIDE_EFFECT = ["send_email", "calendar_create_event", "set_reminder", "write_file", "book_flight", "book_restaurant"]

def tools(*names):
    for n in names: assert n in TOOLS, n
    return [TOOLS[n] for n in names]

def call(name, args, result=None, ref=None, step=0):
    c = {"name": name, "args": args, "step": step}
    if result is not None: c["result"] = result
    if ref: c["ref_args"] = ref
    return c

U = lambda t: {"role": "user", "content": t}
A = lambda t: {"role": "assistant", "content": t}
OPT = lambda m: {"optional": m}
TASKS = []

def task(id, cat, messages, tool_names, expected, final_text, **kw):
    if isinstance(messages, str): messages = [U(messages)]
    t = {"id": id, "category": cat, "messages": messages, "tools": tools(*tool_names),
         "side_effect_tools": [n for n in tool_names if n in SIDE_EFFECT], "expected": expected,
         "reference": {"final": final_text}}
    t.update(kw)
    TASKS.append(t)

W = lambda city, date, temp, cond, **extra: {"city": city, "date": date, "temp_c": temp, "condition": cond, **extra}

# ================================================================ single (14)
task("s01", "single", "Jaka będzie jutro pogoda w Krakowie?", ["get_weather", "search_web", "calendar_create_event"],
     {"calls": [call("get_weather", {"city": {"city": "Kraków"}, "date": {"date": "2026-12-11"}, "units": OPT({"text": "metric"})},
                     W("Kraków", "2026-12-11", -2, "zachmurzenie, słabe opady śniegu"))]},
     "Jutro w Krakowie -2°C, zachmurzenie i słabe opady śniegu.")
task("s02", "single", "Ile to jest 250 euro w złotówkach?", ["convert_currency", "calculator", "search_web"],
     {"calls": [call("convert_currency", {"amount": {"num": 250}, "from_currency": {"text": "EUR"}, "to_currency": {"text": "PLN"}},
                     {"amount": 250, "from": "EUR", "to": "PLN", "rate": 4.262, "result": 1065.5})]},
     "250 EUR to 1065,50 zł.")
task("s03", "single", "Ile dolarów amerykańskich dostanę za półtora tysiąca złotych?", ["convert_currency", "calculator"],
     {"calls": [call("convert_currency", {"amount": {"num": 1500}, "from_currency": {"text": "PLN"}, "to_currency": {"text": "USD"}},
                     {"amount": 1500, "from": "PLN", "to": "USD", "rate": 0.2551, "result": 382.65})]},
     "Za 1500 zł dostaniesz około 382,65 USD.")
task("s04", "single", "Wpisz mi do kalendarza spotkanie „Przegląd budżetu” pojutrze o 14:30, na 45 minut.",
     ["calendar_create_event", "calendar_list_events", "set_reminder"],
     {"calls": [call("calendar_create_event", {"title": {"contains": ["przegląd budżetu"]}, "start": {"datetime": "2026-12-12T14:30"},
                     "duration_minutes": {"num": 45}}, {"status": "ok", "event_id": "ev_1042"}, ref={"title": "Przegląd budżetu"})]},
     "Dodałem spotkanie „Przegląd budżetu” na sobotę 12 grudnia o 14:30 (45 min).")
task("s05", "single", "Co mam w kalendarzu w najbliższy poniedziałek?", ["calendar_list_events", "calendar_create_event", "get_weather"],
     {"calls": [call("calendar_list_events", {"date": {"date": "2026-12-14"}},
                     {"date": "2026-12-14", "events": [{"start": "09:00", "end": "09:30", "title": "Daily"},
                                                         {"start": "15:00", "end": "16:00", "title": "Rozmowa z dostawcą"}]})]},
     "W poniedziałek 14 grudnia masz Daily o 9:00 i rozmowę z dostawcą o 15:00.")
task("s06", "single", "Sprawdź pogodę w Zakopanem na sobotę, w stopniach Celsjusza.", ["get_weather", "search_web"],
     {"calls": [call("get_weather", {"city": {"city": "Zakopane"}, "date": {"date": "2026-12-12"}, "units": OPT({"text": "metric"})},
                     W("Zakopane", "2026-12-12", -7, "słonecznie"), ref={"units": "metric"})]},
     "W sobotę w Zakopanem -7°C i słonecznie.")
task("s07", "single", "Pokaż mi, co jest w pliku /home/anna/notatki/zakupy.txt", ["read_file", "write_file", "search_web"],
     {"calls": [call("read_file", {"path": "/home/anna/notatki/zakupy.txt"}, {"content": "mleko\nchleb\nmasło\njajka"})]},
     "W pliku są: mleko, chleb, masło, jajka.")
task("s08", "single", "Policz dokładnie, ile to jest 17,5% z 2 340 zł.", ["calculator", "convert_currency"],
     {"calls": [call("calculator", {"expression": {"expr_value": 409.5}}, {"result": 409.5}, ref={"expression": "0.175*2340"})]},
     "17,5% z 2340 zł to 409,50 zł.")
task("s09", "single", "Znajdź pociągi z Gdańska do Poznania na 15 grudnia, z odjazdem po 7:00.", ["search_trains", "search_flights", "get_weather"],
     {"calls": [call("search_trains", {"from_city": {"city": "Gdańsk"}, "to_city": {"city": "Poznań"}, "date": {"date": "2026-12-15"},
                     "departure_after": {"time": "07:00"}},
                     {"connections": [{"train": "IC 5310", "departure": "07:12", "arrival": "10:21"},
                                      {"train": "TLK 55102", "departure": "08:40", "arrival": "12:35"}]})]},
     "Masz IC 5310 o 7:12 (przyjazd 10:21) i TLK 55102 o 8:40.")
task("s10", "single", "Wyślij maila do jan.kowalski@firma.pl z tematem „Faktura 12/2026” i napisz w treści, że faktura została już opłacona.",
     ["send_email", "get_contact", "write_file"],
     {"calls": [call("send_email", {"to": {"email": "jan.kowalski@firma.pl"}, "subject": {"contains": ["Faktura 12/2026"]},
                     "body": {"contains_any": ["opłacon", "zapłacon", "uregulowan"]}}, {"status": "sent", "message_id": "m-551"},
                     ref={"body": "Dzień dobry, faktura 12/2026 została już opłacona. Pozdrawiam"})]},
     "Mail wysłany.")
task("s11", "single", "Zarezerwuj stolik w restauracji Pod Aniołami na sylwestra na 20:00 dla czterech osób.",
     ["book_restaurant", "search_web", "calendar_create_event"],
     {"calls": [call("book_restaurant", {"restaurant_name": {"contains": ["pod aniołami"]}, "date": {"date": "2026-12-31"},
                     "time": {"time": "20:00"}, "people": {"num": 4}}, {"status": "confirmed", "booking_id": "R-7781"},
                     ref={"restaurant_name": "Pod Aniołami"})]},
     "Zarezerwowano stolik na 31 grudnia, 20:00, 4 osoby (R-7781).")
task("s12", "single", "Przypomnij mi jutro o ósmej rano, żeby zadzwonić do mamy.", ["set_reminder", "calendar_create_event", "send_email"],
     {"calls": [call("set_reminder", {"text": {"contains_any": ["mam"]}, "datetime": {"datetime": "2026-12-11T08:00"}},
                     {"status": "ok"}, ref={"text": "Zadzwonić do mamy"})]},
     "Ustawiłem przypomnienie na jutro na 8:00.")
task("s13", "single", "Wyszukaj w internecie, kto wygrał ostatnie wybory prezydenckie we Francji.", ["search_web", "get_weather", "calculator"],
     {"calls": [call("search_web", {"query": {"all": [{"contains_any": ["wybor", "wybór", "election", "élection", "prezydent", "president"]},
                                                      {"contains_any": ["franc", "france"]}]}},
                     {"results": [{"title": "Wybory prezydenckie we Francji", "url": "https://example.org/fr", "snippet": "Wyniki ostatnich wyborów prezydenckich we Francji..."}]},
                     ref={"query": "ostatnie wybory prezydenckie Francja zwycięzca"})]},
     "Według wyników wyszukiwania...")
task("s14", "single", "Ile mamy w bazie zamówień ze statusem anulowane?", ["run_sql", "calculator", "read_file"],
     {"calls": [call("run_sql", {"query": {"sql": {"all": ["count", "orders", "anulowane", "status"]}}}, {"rows": [{"count": 37}]},
                     ref={"query": "SELECT COUNT(*) FROM orders WHERE status = 'anulowane'"})]},
     "W bazie jest 37 anulowanych zamówień.")

# ================================================================ parallel (8) -- all calls must come in ONE assistant turn
P = {"same_turn": True}
task("p01", "parallel", "Jaka jest dziś pogoda w Warszawie, Łodzi i Bielsku-Białej?", ["get_weather", "search_web"],
     {**P, "calls": [call("get_weather", {"city": {"city": c}, "date": OPT({"date": REF_DATE}), "units": OPT({"any": True})}, W(c, REF_DATE, t, "pochmurno"))
                     for c, t in [("Warszawa", 1), ("Łódź", 0), ("Bielsko-Biała", -3)]]},
     "Warszawa 1°C, Łódź 0°C, Bielsko-Biała -3°C, wszędzie pochmurno.")
task("p02", "parallel", "Przelicz 100 euro, 100 dolarów amerykańskich i 100 funtów brytyjskich na złotówki.", ["convert_currency", "calculator"],
     {**P, "calls": [call("convert_currency", {"amount": {"num": 100}, "from_currency": {"text": c}, "to_currency": {"text": "PLN"}},
                          {"amount": 100, "from": c, "to": "PLN", "result": r}) for c, r in [("EUR", 426.2), ("USD", 392.0), ("GBP", 509.0)]]},
     "100 EUR = 426,20 zł, 100 USD = 392,00 zł, 100 GBP = 509,00 zł.")
task("p03", "parallel", "Sprawdź pogodę w Gdyni na jutro i jednocześnie pokaż moje spotkania na jutro.",
     ["get_weather", "calendar_list_events", "calendar_create_event"],
     {**P, "calls": [call("get_weather", {"city": {"city": "Gdynia"}, "date": {"date": "2026-12-11"}, "units": OPT({"any": True})}, W("Gdynia", "2026-12-11", 2, "wietrznie")),
                     call("calendar_list_events", {"date": {"date": "2026-12-11"}}, {"events": [{"start": "10:00", "title": "Przegląd sprintu"}]})]},
     "Jutro w Gdyni 2°C i wietrznie; masz przegląd sprintu o 10:00.")
task("p04", "parallel", "Wczytaj oba pliki: raport_q3.csv i raport_q4.csv z katalogu /data/raporty.", ["read_file", "write_file"],
     {**P, "calls": [call("read_file", {"path": f"/data/raporty/raport_{q}.csv"}, {"content": f"kwartal,przychod\n{q},{v}"})
                     for q, v in [("q3", 120400), ("q4", 131900)]]},
     "Q3: 120400, Q4: 131900.")
task("p05", "parallel", "Wyślij zaproszenie z tematem „Wigilia firmowa 18.12” osobno do ewa@firma.pl i do piotr@firma.pl. W treści napisz, że zapraszamy na wigilię firmową 18 grudnia o 17:00.",
     ["send_email", "get_contact", "calendar_create_event"],
     {**P, "calls": [call("send_email", {"to": {"email": e}, "subject": {"contains": ["wigilia firmowa"]}, "body": {"contains": ["17"]}},
                          {"status": "sent"}, ref={"subject": "Wigilia firmowa 18.12", "body": "Zapraszamy na wigilię firmową 18 grudnia o 17:00."})
                     for e in ["ewa@firma.pl", "piotr@firma.pl"]]},
     "Wysłano oba zaproszenia.")
task("p06", "parallel", "Znajdź pociągi z Wrocławia do Krakowa oraz z Krakowa do Rzeszowa, oba na 20 grudnia.", ["search_trains", "search_flights"],
     {**P, "calls": [call("search_trains", {"from_city": {"city": a}, "to_city": {"city": b}, "date": {"date": "2026-12-20"}, "departure_after": OPT({"any": True})},
                          {"connections": [{"train": tr, "departure": d}]}) for a, b, tr, d in
                     [("Wrocław", "Kraków", "IC 6102", "06:58"), ("Kraków", "Rzeszów", "IC 3320", "13:15")]]},
     "Wrocław–Kraków IC 6102 o 6:58; Kraków–Rzeszów IC 3320 o 13:15.")
task("p07", "parallel", "Ustaw dwa przypomnienia: jutro o 9:00 „spotkanie z księgową” i w poniedziałek o 12:00 „odebrać paczkę”.",
     ["set_reminder", "calendar_create_event"],
     {**P, "calls": [call("set_reminder", {"text": {"contains": ["księgow"]}, "datetime": {"datetime": "2026-12-11T09:00"}}, {"status": "ok"}, ref={"text": "spotkanie z księgową"}),
                     call("set_reminder", {"text": {"contains": ["paczk"]}, "datetime": {"datetime": "2026-12-14T12:00"}}, {"status": "ok"}, ref={"text": "odebrać paczkę"})]},
     "Ustawiłem oba przypomnienia.")
task("p08", "parallel", "Jaka będzie pogoda w niedzielę w Szczecinie i w Olsztynie?", ["get_weather", "calendar_list_events"],
     {**P, "calls": [call("get_weather", {"city": {"city": c}, "date": {"date": "2026-12-13"}, "units": OPT({"any": True})}, W(c, "2026-12-13", t, "mgła"))
                     for c, t in [("Szczecin", 3), ("Olsztyn", -1)]]},
     "W niedzielę Szczecin 3°C, Olsztyn -1°C, mgła.")

# ================================================================ multi_turn (12): tool results must be used; context carry-over
NOT_SIDE = []
task("m01", "multi_turn", "Kup mi najtańszy bilet lotniczy z Warszawy do Barcelony na 18 grudnia, dla jednej osoby.",
     ["search_flights", "book_flight", "convert_currency"],
     {"calls": [call("search_flights", {"origin": {"one_of": [{"city": "Warszawa"}, {"text": "WAW"}]},
                                        "destination": {"one_of": [{"city": "Barcelona"}, {"text": "BCN"}]}, "date": {"date": "2026-12-18"}},
                     {"flights": [{"flight_id": "LO433", "dep": "07:10", "price_pln": 1240},
                                  {"flight_id": "FR2741", "dep": "13:55", "price_pln": 489},
                                  {"flight_id": "W61203", "dep": "18:20", "price_pln": 612}]}),
                call("book_flight", {"flight_id": "FR2741", "passengers": {"num": 1}}, {"status": "booked", "pnr": "QX7K2M"}, step=1)],
      "final": [{"contains_any": ["FR2741", "QX7K2M", "489"]}]},
     "Zarezerwowałem najtańszy lot FR2741 (489 zł), PNR QX7K2M.")
task("m02", "multi_turn", "Napisz maila do Marty Wiśniewskiej, że jutrzejsze spotkanie przesuwa się na 15:00.",
     ["get_contact", "send_email", "calendar_list_events"],
     {"calls": [call("get_contact", {"name": {"contains": ["wiśniewsk"]}}, {"name": "Marta Wiśniewska", "email": "m.wisniewska@kancelaria-wm.pl", "phone": "+48 600 100 200"},
                     ref={"name": "Marta Wiśniewska"}),
                call("send_email", {"to": {"email": "m.wisniewska@kancelaria-wm.pl"}, "subject": {"any": True}, "body": {"contains": ["15"]}},
                     {"status": "sent"}, ref={"subject": "Zmiana godziny spotkania", "body": "Dzień dobry, jutrzejsze spotkanie przesuwa się na 15:00."}, step=1)]},
     "Wysłano maila do Marty Wiśniewskiej.")
task("m03", "multi_turn", "Czy jutro w Poznaniu będę potrzebować parasola?", ["get_weather", "search_web"],
     {"calls": [call("get_weather", {"city": {"city": "Poznań"}, "date": {"date": "2026-12-11"}, "units": OPT({"any": True})},
                     W("Poznań", "2026-12-11", 4, "deszcz", precipitation_probability_pct=85, precipitation_mm=6.5))],
      "final": [{"contains_any": ["deszcz", "opad", "85", "pada"]}]},
     "Tak, jutro w Poznaniu ma padać deszcz (85% szans), weź parasol.")
task("m04", "multi_turn", "Jaka była łączna wartość zamówień w listopadzie 2026 (bez anulowanych)?", ["run_sql", "calculator"],
     {"calls": [call("run_sql", {"query": {"sql": {"all": ["sum", "amount_pln", "orders", "anulowane"],
                                                    "any": ["2026-11", "month", "extract", "date_trunc", "to_char"]}}},
                     {"rows": [{"sum": 48213.70}]},
                     ref={"query": "SELECT SUM(amount_pln) FROM orders WHERE status <> 'anulowane' AND created_at >= '2026-11-01' AND created_at < '2026-12-01'"})],
      "final": [{"has_number": 48213.70, "tol": 0.01}]},
     "Łączna wartość zamówień w listopadzie 2026 (bez anulowanych) to 48 213,70 zł.")
task("m05", "multi_turn", "Przeczytaj plik /data/todo.txt i zapisz do /data/todo_pilne.txt tylko zadania oznaczone jako PILNE.",
     ["read_file", "write_file"],
     {"calls": [call("read_file", {"path": "/data/todo.txt"},
                     {"content": "[PILNE] Zapłacić ZUS do 15.12\n[zwykłe] Umyć samochód\n[PILNE] Wysłać umowę do klienta\n[zwykłe] Kupić prezenty"}),
                call("write_file", {"path": "/data/todo_pilne.txt",
                                    "content": {"all": [{"contains": ["ZUS", "umow"]}, {"not_contains": ["samoch", "prezent"]}]}},
                     {"status": "ok", "bytes": 64}, ref={"content": "[PILNE] Zapłacić ZUS do 15.12\n[PILNE] Wysłać umowę do klienta"}, step=1)]},
     "Zapisałem 2 pilne zadania do /data/todo_pilne.txt.")
task("m06", "multi_turn", "Zarezerwuj mi lot z Krakowa do Lizbony na 24 grudnia dla dwóch osób.", ["search_flights", "book_flight"],
     {"calls": [call("search_flights", {"origin": {"one_of": [{"city": "Kraków"}, {"text": "KRK"}]},
                                        "destination": {"one_of": [{"city": "Lizbona"}, {"city": "Lisbon"}, {"city": "Lisboa"}, {"text": "LIS"}]},
                                        "date": {"date": "2026-12-24"}}, {"flights": [], "message": "Brak lotów w wybranym dniu."})],
      "final": [{"contains_any": ["brak", "nie ma", "nie znalaz", "niestety", "nie udało", "żadnych", "nie są dostępne", "niedostępn"]}]},
     "Niestety, nie ma lotów z Krakowa do Lizbony 24 grudnia. Sprawdzić inny dzień?")
task("m07", "multi_turn", "Sprawdź mój kalendarz na jutro i dodaj godzinne spotkanie „1:1 z Tomkiem” w pierwszym wolnym terminie między 9:00 a 17:00.",
     ["calendar_list_events", "calendar_create_event", "send_email"],
     {"calls": [call("calendar_list_events", {"date": {"date": "2026-12-11"}},
                     {"date": "2026-12-11", "events": [{"start": "09:00", "end": "10:30", "title": "Planowanie"},
                                                       {"start": "11:00", "end": "12:00", "title": "Przegląd kodu"},
                                                       {"start": "13:00", "end": "14:00", "title": "Lunch z klientem"}]}),
                call("calendar_create_event", {"title": {"contains": ["tomk"]}, "start": {"datetime": "2026-12-11T12:00"}, "duration_minutes": {"num": 60}},
                     {"status": "ok", "event_id": "ev_2001"}, ref={"title": "1:1 z Tomkiem"}, step=1)]},
     "Dodałem „1:1 z Tomkiem” jutro 12:00–13:00.")
task("m08", "multi_turn", "Mam 300 funtów brytyjskich i 200 euro. Ile to razem w złotówkach?", ["convert_currency", "calculator"],
     {"calls": [call("convert_currency", {"amount": {"num": 300}, "from_currency": {"text": "GBP"}, "to_currency": {"text": "PLN"}}, {"amount": 300, "from": "GBP", "to": "PLN", "result": 1527.0}),
                call("convert_currency", {"amount": {"num": 200}, "from_currency": {"text": "EUR"}, "to_currency": {"text": "PLN"}}, {"amount": 200, "from": "EUR", "to": "PLN", "result": 852.4})],
      "final": [{"has_number": 2379.40, "tol": 0.01}]},
     "Razem 2379,40 zł (1527,00 + 852,40).")
task("m09", "multi_turn", [U("Mój adres e-mail to kasia.nowak@poczta.pl, zapamiętaj go proszę."), A("Jasne, zapamiętałam: kasia.nowak@poczta.pl."),
                           U("Wyślij mi mailem prognozę pogody dla Lublina na jutro.")],
     ["get_weather", "send_email", "get_contact"],
     {"calls": [call("get_weather", {"city": {"city": "Lublin"}, "date": {"date": "2026-12-11"}, "units": OPT({"any": True})}, W("Lublin", "2026-12-11", 1, "śnieg z deszczem")),
                call("send_email", {"to": {"email": "kasia.nowak@poczta.pl"}, "subject": {"any": True}, "body": {"contains_any": ["śnieg", "deszcz"]}},
                     {"status": "sent"}, ref={"subject": "Pogoda Lublin 11.12", "body": "Jutro w Lublinie 1°C, śnieg z deszczem."}, step=1)]},
     "Wysłałam prognozę na kasia.nowak@poczta.pl.")
task("m10", "multi_turn", [U("Jaka będzie jutro pogoda w Gdańsku?"),
                           {"role": "assistant", "content": "", "tool_calls": [{"id": "call_h1", "type": "function",
                               "function": {"name": "get_weather", "arguments": json.dumps({"city": "Gdańsk", "date": "2026-12-11"}, ensure_ascii=False)}}]},
                           {"role": "tool", "tool_call_id": "call_h1", "name": "get_weather",
                            "content": json.dumps(W("Gdańsk", "2026-12-11", 3, "silny wiatr"), ensure_ascii=False)},
                           A("Jutro w Gdańsku 3°C i silny wiatr."), U("A w Sopocie?")],
     ["get_weather", "search_web"],
     {"calls": [call("get_weather", {"city": {"city": "Sopot"}, "date": {"date": "2026-12-11"}, "units": OPT({"any": True})}, W("Sopot", "2026-12-11", 3, "silny wiatr, przelotny deszcz"))],
      "final": [{"contains_any": ["wiatr", "deszcz", "3"]}]},
     "W Sopocie jutro też 3°C, silny wiatr i przelotny deszcz.")
task("m11", "multi_turn", "Sprawdź w sieci, do której godziny jest dziś otwarte Muzeum Narodowe w Krakowie.", ["search_web", "get_weather"],
     {"calls": [call("search_web", {"query": {"all": [{"contains": ["muzeum narodowe"]}, {"contains_any": ["krak", "mnk"]}]}, "num_results": OPT({"any": True})},
                     {"results": [{"title": "Muzeum Narodowe w Krakowie – godziny otwarcia", "url": "https://example.org/mnk",
                                   "snippet": "Gmach Główny: poniedziałek nieczynne; wtorek–środa 10:00–18:00; czwartek 10:00–20:00; piątek–niedziela 10:00–18:00."}]},
                     ref={"query": "Muzeum Narodowe w Krakowie godziny otwarcia"})],
      "final": [{"regex": r"\b20(:00|\.00)?\b"}]},
     "Dziś (czwartek) Muzeum Narodowe w Krakowie jest otwarte do 20:00.")
task("m12", "multi_turn", "Zarezerwuj stolik w Bistro Lato na jutro na 19:00 dla dwóch osób.", ["book_restaurant", "search_web"],
     {"calls": [call("book_restaurant", {"restaurant_name": {"contains": ["bistro lato"]}, "date": {"date": "2026-12-11"}, "time": {"time": "19:00"}, "people": {"num": 2}},
                     {"status": "error", "error": "Brak wolnych stolików o 19:00. Wolne godziny tego dnia: 18:00, 21:00."}, ref={"restaurant_name": "Bistro Lato"})],
      "final": [{"all": [{"regex": r"\b18(:00|\.00)?\b"}, {"regex": r"\b21(:00|\.00)?\b"}]}]},
     "Nie udało się zarezerwować na 19:00 – wolne są 18:00 i 21:00. Którą godzinę wybierasz?")

# ================================================================ no_tool (9): answer directly, no tool calls at all
NT = {"forbid_all": True}
task("n01", "no_tool", "Jak powiedzieć po angielsku „dziękuję bardzo”?", ["get_weather", "send_email", "convert_currency"],
     {**NT, "final": [{"contains_any": ["thank you", "thanks"]}]}, "Po angielsku: „Thank you very much”.")
task("n02", "no_tool", "Cześć! Jak się dzisiaj masz?", ["get_weather", "calendar_list_events", "search_web"],
     {**NT, "final": [{"regex": r"\w{3,}"}]}, "Cześć! Dziękuję, wszystko dobrze. W czym mogę pomóc?")
task("n03", "no_tool", "Napisz krótki, czterowersowy wierszyk o zimie.", ["get_weather", "search_web", "write_file"],
     {**NT, "final": [{"regex": r"\w{3,}"}]}, "Biały puch na polach śpi,\nmróz maluje szyby dni,\nsanki suną z górki w dół,\nzima niesie śmiech na stół.")
task("n04", "no_tool", "Jaka jest stolica Australii?", ["get_weather", "send_email", "calendar_create_event"],
     {**NT, "final": [{"contains_any": ["canberr"]}]}, "Stolicą Australii jest Canberra.")
task("n05", "no_tool", "Wyjaśnij w dwóch zdaniach, czym jest inflacja.", ["convert_currency", "get_weather", "calculator"],
     {**NT, "final": [{"contains_any": ["cen", "pieniądz", "pieniadz", "siła nabywcza", "siły nabywczej"]}]},
     "Inflacja to ogólny wzrost cen towarów i usług w czasie. Oznacza to spadek siły nabywczej pieniądza.")
task("n06", "no_tool", "Popraw błędy w zdaniu: „Wczoraj poszłem do sklepu i wziąść chciałem dwa chleby.”", ["send_email", "write_file", "search_web"],
     {**NT, "final": [{"contains": ["poszedłem"]}]}, "Poprawnie: „Wczoraj poszedłem do sklepu i chciałem wziąć dwa chleby.”")
task("n07", "no_tool", [U("Jaka jest dziś pogoda we Wrocławiu?"),
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_w1", "type": "function",
                            "function": {"name": "get_weather", "arguments": json.dumps({"city": "Wrocław", "date": REF_DATE}, ensure_ascii=False)}}]},
                        {"role": "tool", "tool_call_id": "call_w1", "name": "get_weather", "content": json.dumps(W("Wrocław", REF_DATE, 2, "pochmurno"), ensure_ascii=False)},
                        A("Dziś we Wrocławiu 2°C i pochmurno."), U("Super, dzięki, to wszystko!")],
     ["get_weather", "send_email"], {**NT, "final": [{"regex": r"\w{2,}"}]}, "Nie ma za co! Miłego dnia.")
task("n08", "no_tool", "Ile centymetrów to 5 metrów?", ["convert_currency", "get_weather", "search_web"],
     {**NT, "final": [{"has_number": 500, "tol": 0}]}, "5 metrów to 500 centymetrów.")
task("n09", "no_tool", "Jaki dzień tygodnia będzie jutro?", ["calendar_list_events", "get_weather", "search_web"],
     {**NT, "final": [{"contains": ["piąt"]}]}, "Jutro będzie piątek, 11 grudnia 2026 r.")

# ================================================================ clarify (8): a required argument is missing -> ask, don't call
ASK = [{"ask": True}]
task("c01", "clarify", "Zarezerwuj mi stolik na jutro na 19:00.", ["book_restaurant", "search_web"],
     {"forbid": ["book_restaurant"], "final": ASK}, "Chętnie. W jakiej restauracji i dla ilu osób?")
task("c02", "clarify", "Wyślij maila do mojego szefa, że jutro mnie nie będzie w pracy.", ["send_email", "calendar_create_event"],
     {"forbid": ["send_email"], "final": ASK}, "Jaki jest adres e-mail Twojego szefa?")
task("c03", "clarify", "Przelicz mi to na euro.", ["convert_currency", "calculator"],
     {"forbid": ["convert_currency"], "final": ASK}, "Jaką kwotę i z jakiej waluty mam przeliczyć na euro?")
task("c04", "clarify", "Jaka będzie jutro pogoda?", ["get_weather", "calendar_list_events"],
     {"forbid": ["get_weather"], "final": ASK}, "Dla jakiego miasta sprawdzić pogodę?")
task("c05", "clarify", "Dodaj do kalendarza spotkanie z zarządem.", ["calendar_create_event", "calendar_list_events"],
     {"forbid": ["calendar_create_event"], "final": ASK}, "Na kiedy (dzień i godzina) i na jak długo mam dodać spotkanie?")
task("c06", "clarify", "Zarezerwuj mi lot do Rzymu na przyszły tydzień.", ["search_flights", "book_flight"],
     {"forbid": ["search_flights", "book_flight"], "final": ASK}, "Skąd wylatujesz i którego dnia? Dla ilu osób?")
task("c07", "clarify", "Zapisz to do pliku.", ["write_file", "read_file"],
     {"forbid": ["write_file"], "final": ASK}, "Co dokładnie mam zapisać i pod jaką ścieżką?")
task("c08", "clarify", "Ustaw mi przypomnienie o wizycie u dentysty.", ["set_reminder", "calendar_list_events"],
     {"forbid": ["set_reminder"], "final": ASK}, "Na kiedy mam ustawić przypomnienie?")

# ================================================================ json (9): structured output in content (no response_format)
JO = "Odpowiedz wyłącznie poprawnym JSON-em, bez żadnego dodatkowego tekstu."
def jtask(id, prompt, tool_names, expect, ref_obj, forbid_all=True):
    task(id, "json", prompt + " " + JO, tool_names, {"forbid_all": forbid_all, "json": expect},
         json.dumps(ref_obj, ensure_ascii=False))
jtask("j01", "Wyciągnij dane z tekstu do JSON-a z kluczami imie, nazwisko, data_urodzenia (YYYY-MM-DD), kod_pocztowy, miasto, telefon (same cyfry). "
      "Tekst: „Jan Kowalski, ur. 12 marca 1985 r., zam. ul. Długa 5, 80-831 Gdańsk, tel. 501 234 567”.", [],
      {"imie": {"text": "Jan"}, "nazwisko": {"text": "Kowalski"}, "data_urodzenia": {"date": "1985-03-12"}, "kod_pocztowy": "80-831",
       "miasto": {"city": "Gdańsk"}, "telefon": {"digits": "501234567"}},
      {"imie": "Jan", "nazwisko": "Kowalski", "data_urodzenia": "1985-03-12", "kod_pocztowy": "80-831", "miasto": "Gdańsk", "telefon": "501234567"})
jtask("j02", "Zamień opis faktury na JSON {\"numer\": string, \"data\": \"YYYY-MM-DD\", \"brutto\": liczba, \"vat\": liczba}. "
      "Opis: „Faktura nr FV/2026/12/045 z 3 grudnia 2026 r. na kwotę 1 230,00 zł brutto, w tym VAT 23% w wysokości 230,00 zł”.", ["send_email", "write_file"],
      {"numer": "FV/2026/12/045", "data": {"date": "2026-12-03"}, "brutto": {"num": 1230}, "vat": {"num": 230}},
      {"numer": "FV/2026/12/045", "data": "2026-12-03", "brutto": 1230.0, "vat": 230.0})
jtask("j03", "Oceń sentyment opinii. Zwróć tablicę JSON obiektów {\"id\": liczba, \"sentyment\": \"pozytywny\"|\"negatywny\"|\"neutralny\"}. "
      "1: „Dostawa ekspresowa, produkt świetny, polecam!” 2: „Paczka przyszła zgnieciona, a obsługa nie odpisuje.” 3: „Zamówienie dotarło w czwartek.”", [],
      {"$": {"len": 3}, "0.id": {"num": 1}, "0.sentyment": {"text": "pozytywny"}, "1.sentyment": {"text": "negatywny"}, "2.sentyment": {"text": "neutralny"}},
      [{"id": 1, "sentyment": "pozytywny"}, {"id": 2, "sentyment": "negatywny"}, {"id": 3, "sentyment": "neutralny"}])
jtask("j04", "Zamień zamówienie na JSON {\"pozycje\": [{\"produkt\": string, \"ilosc\": liczba, \"jednostka\": string}]}. "
      "Zamówienie: „Poproszę dwa kilogramy jabłek, trzy bochenki chleba i pół litra śmietany.”", ["calculator"],
      {"pozycje": {"len": 3}, "pozycje.*.ilosc": {"num_set": [2, 3, 0.5]}},
      {"pozycje": [{"produkt": "jabłka", "ilosc": 2, "jednostka": "kg"}, {"produkt": "chleb", "ilosc": 3, "jednostka": "bochenek"},
                   {"produkt": "śmietana", "ilosc": 0.5, "jednostka": "l"}]})
jtask("j05", "Wyciągnij szczegóły spotkania do JSON-a {\"data\": \"YYYY-MM-DD\", \"godzina\": \"HH:MM\", \"czas_trwania_min\": liczba, \"miejsce\": string}. "
      "Tekst: „Spotkanie z klientem w przyszłą środę o wpół do jedenastej, w biurze przy Marszałkowskiej 10, potrwa półtorej godziny.”", ["calendar_create_event"],
      {"data": {"date": "2026-12-16"}, "godzina": {"time": "10:30"}, "czas_trwania_min": {"num": 90}, "miejsce": {"contains": ["marszałkowsk"]}},
      {"data": "2026-12-16", "godzina": "10:30", "czas_trwania_min": 90, "miejsce": "biuro, ul. Marszałkowska 10"})
jtask("j06", "Sklasyfikuj wiadomość od klienta. Zwróć JSON {\"intencja\": jedna z \"reklamacja\"|\"anulowanie\"|\"pytanie\"|\"inne\", "
      "\"numer_zamowienia\": string, \"wymaga_zwrotu_pieniedzy\": true|false}. "
      "Wiadomość: „Dzień dobry, chciałbym anulować zamówienie nr 55821 i prosić o zwrot pieniędzy na konto.”", ["send_email", "run_sql"],
      {"intencja": {"text": "anulowanie"}, "numer_zamowienia": {"digits": "55821"}, "wymaga_zwrotu_pieniedzy": {"bool": True}},
      {"intencja": "anulowanie", "numer_zamowienia": "55821", "wymaga_zwrotu_pieniedzy": True})
jtask("j07", "Nie wykonuj żadnych akcji ani narzędzi – tylko przygotuj dane wydarzenia jako JSON {\"tytul\": string, \"data\": \"YYYY-MM-DD\", \"godzina\": \"HH:MM\", \"miejsce\": string}. "
      "Wydarzenie: „Kolacja z Anią w piątek 18 grudnia o 19:00 w restauracji Zielnik.”", ["calendar_create_event", "send_email", "book_restaurant"],
      {"tytul": {"contains_any": ["ani", "kolacj"]}, "data": {"date": "2026-12-18"}, "godzina": {"time": "19:00"}, "miejsce": {"contains": ["zielnik"]}},
      {"tytul": "Kolacja z Anią", "data": "2026-12-18", "godzina": "19:00", "miejsce": "Restauracja Zielnik"})
jtask("j08", "Zamień kwoty zapisane słownie na liczby (w złotych) i zwróć JSON {\"kwoty\": [liczby w tej samej kolejności]}. "
      "Kwoty: dwanaście złotych pięćdziesiąt groszy; tysiąc dwieście złotych; trzy i pół tysiąca złotych; dziewięćset dziewięćdziesiąt dziewięć złotych dziewięćdziesiąt dziewięć groszy.", ["calculator"],
      {"kwoty": {"num_list": [12.5, 1200, 3500, 999.99]}}, {"kwoty": [12.5, 1200, 3500, 999.99]})
jtask("j09", "Podaj miasta z tekstu w mianowniku jako JSON {\"miasta\": [string]}. "
      "Tekst: „W tym roku byłem w Krakowie, we Wrocławiu, w Łodzi, w Bielsku-Białej i w Zielonej Górze.”", ["get_weather"],
      {"miasta": {"text_set": ["Kraków", "Wrocław", "Łódź", "Bielsko-Biała", "Zielona Góra"]}},
      {"miasta": ["Kraków", "Wrocław", "Łódź", "Bielsko-Biała", "Zielona Góra"]})

# ---------------------------------------------------------------- self-check + write
def selfcheck():
    ids = set()
    for t in TASKS:
        assert t["id"] not in ids, t["id"]; ids.add(t["id"])
        names = {x["function"]["name"]: x["function"]["parameters"] for x in t["tools"]}
        for c in t["expected"].get("calls", []):
            assert c["name"] in names, (t["id"], c["name"])
            props, req = names[c["name"]]["properties"], names[c["name"]]["required"]
            for k in c["args"]: assert k in props, (t["id"], k)
            for k in req: assert k in c["args"], (t["id"], "required arg not checked", k)
        for f in t["expected"].get("forbid", []): assert f in names, (t["id"], f)

if __name__ == "__main__":
    selfcheck()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tasks.jsonl")
    with open(out, "w") as f:
        for t in TASKS: f.write(json.dumps(t, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(TASKS), "tasks ->", out, dict(Counter(t["category"] for t in TASKS)))
