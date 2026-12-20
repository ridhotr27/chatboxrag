"""Generate tests/data/smoke.pdf, an invented document for the Ollama smoke test.

Everything in it is fictional and safe to share.
Run: python tests/data/make_smoke_pdf.py
"""

import runpy
import textwrap
from pathlib import Path

make_pdf = runpy.run_path(str(Path(__file__).with_name("make_sample_pdf.py")))["make_pdf"]

# Each page is a list of paragraphs.
SMOKE_PAGES: list[list[str]] = [
    [
        "Marigold Bicycle Workshop: Visitor and Customer Guide",
        "Marigold Bicycle Workshop is an invented business used for software testing. "
        "The shop sits at the end of a narrow lane beside an old water mill, and it is run "
        "by a small team of mechanics who enjoy explaining how things work. This guide "
        "describes how the shop operates, what customers can expect, and how to get in touch.",
        "Opening hours. The front counter is open from nine in the morning until six in the "
        "evening, Tuesday through Friday. On Saturdays the doors open at ten and close at "
        "four. The workshop is closed every Monday so that the mechanics can order parts, "
        "clean their benches and calibrate their tools. On public holidays a notice is hung "
        "in the window one week ahead.",
        "Booking a repair. You can book a service at the counter or by leaving a message. A "
        "mechanic inspects the bicycle with you, writes down every fault that can be seen, and "
        "gives a written estimate before any work begins. No work that raises the estimate is "
        "carried out until you have agreed to it. Simple jobs such as replacing a brake cable "
        "or patching a tube are often finished while you wait, while wheel rebuilding and "
        "frame alignment usually take several working days.",
        "What to bring. Please remove baskets, child seats and loose bags before handing over "
        "your bicycle. If it has a lock built into the frame, bring the key. Electric bicycles "
        "must be left with their battery and charger, because many faults only appear when the "
        "motor is under load. Riders who bring a muddy bicycle are welcome to use the hose in "
        "the yard before the inspection.",
        "The waiting corner. A bench, a kettle and a shelf of old cycling magazines are "
        "available near the window. Children are welcome but must stay out of the repair area, "
        "where sharp tools, solvents and heavy stands are in use. Dogs may wait with their "
        "owners as long as they are kept on a short lead.",
        "Weather and access. The lane floods now and then after heavy rain. When that happens, "
        "use the footbridge by the mill and wheel your bicycle across. There is a ramp beside "
        "the front step for trailers, tandems and adapted cycles, and a rail where you can "
        "lean a frame while you open the door. Ask a mechanic if you need a hand lifting.",
        "Our workbenches. Each mechanic keeps a personal set of spanners, and shared tools hang "
        "on a painted board so that a missing one is noticed at once. Used oil and worn tyres "
        "are collected separately and sent for recycling every few weeks.",
        "Safety on the premises. Please do not ride inside the yard or through the doorway. "
        "Stands, hoses and open crates can be hard to see, especially in the evening. A first "
        "aid kit hangs beside the sink, and every mechanic knows where to find the "
        "extinguisher. Tell us at once if you notice a spill or a loose floor tile.",
    ],
    [
        "Purchases, returns and payment",
        "The shop sells a modest range of lights, bells, tyres, gloves and locks, along with a "
        "few refurbished bicycles that the team has rebuilt from donated frames. Every "
        "refurbished bicycle is test ridden twice and comes with a card listing the parts that "
        "were replaced and the parts that are original.",
        "Refund policy. If you are not happy with something you bought, you may return it for "
        "a full refund within fourteen days of purchase, provided that you show the receipt "
        "and the item is unused. Refunds are paid back by the same method that was used to pay. "
        "Opened tubes of grease, cut lengths of chain and items made to order cannot be "
        "returned unless they are faulty.",
        "Repair guarantee. Work done by our mechanics is guaranteed for ninety days. If the "
        "same fault comes back within that period, we fix it again without charging for "
        "labour. The guarantee does not cover damage caused by a crash, by flooding or by "
        "parts that were fitted somewhere else after the repair.",
        "Paying. We accept cash and bank cards. For jobs expected to cost more than two hundred "
        "euros, a deposit of one quarter of the estimate is requested before parts are ordered. "
        "The remaining amount is due when the bicycle is collected. We do not offer credit and "
        "we do not accept personal cheques.",
        "Membership. Regular riders can join the Marigold Circle for a small yearly fee. "
        "Members receive a ten percent discount on labour, one free safety check each spring "
        "and early notice of evening classes. Membership belongs to one person and cannot be "
        "passed on, although a member may bring a relative to any class at the member price.",
        "Second-hand donations. We gladly accept old frames, wheels and spare parts. Donated "
        "items are sorted in the back room, and anything that cannot be made safe is taken "
        "apart for metal recycling. Donors receive a handwritten thank-you card but no money, "
        "and a donation cannot be reclaimed once the work on it has started.",
        "Fitting advice. A saddle that is too low tires the knees, and handlebars that are too "
        "far away strain the back. A mechanic can check your riding position on the stand and "
        "suggest small changes before you decide whether any new part is needed at all.",
        "Tyres and tubes. We stock the common sizes for city, touring and children's bicycles. "
        "Unusual sizes can be ordered from a supplier, which usually adds a few days. Bring the "
        "old tyre along if you are unsure, because the numbers printed on its side tell us "
        "exactly what will fit your rim. We are happy to show you how to mount it yourself. "
        "Worn valves and perished rim tape are checked at the same time, since either one can "
        "cause a slow leak that looks like a puncture.",
    ],
    [
        "Delivery, contact and community",
        "Home delivery. Customers who cannot collect their bicycle may ask us to bring it to "
        "them with our cargo trike. Delivery costs a flat fee of seven euros for addresses "
        "within ten kilometres of the shop. We do not deliver beyond that distance. Someone "
        "must be at home to receive the bicycle and sign the collection slip.",
        "Uncollected bicycles. A finished bicycle is stored free of charge for one month. After "
        "that, a small storage charge is added for each week. We make at least three attempts "
        "to reach the owner before any bicycle is treated as abandoned and donated to a local "
        "school project.",
        "Getting in touch. Questions, suggestions and formal complaints can be written to "
        "help@marigold-bikes.example, and a member of the team replies within two working "
        "days. Please include your job number if your message concerns a repair. We do not "
        "give price estimates by message, since a fair estimate needs a look at the bicycle.",
        "Evening classes. On the first Thursday of each month the workshop hosts a class on "
        "basic maintenance. Participants learn how to repair a puncture, adjust brakes and "
        "keep a chain clean. Tools are provided, and places are limited to eight people so "
        "that everyone gets time at a stand.",
        "Lost property. Gloves, keys and water bottles left behind are kept in a wooden box "
        "under the counter. Anything not claimed by the end of the season is given to charity. "
        "Please label your accessories, which makes it far easier to return them to you.",
        "Volunteering. Neighbours who like to tinker can help on community afternoons, sorting "
        "bolts, truing donated wheels and brewing tea. No experience is needed, though closed "
        "shoes are expected and long hair should be tied back near moving chains.",
        "Group rides. In the warmer months a relaxed ride leaves from the yard once a fortnight. "
        "The pace suits beginners, the route follows the river path, and every rider brings "
        "their own water, a spare tube and a working pair of lights.",
        "School visits. Teachers may arrange for a class to see how a gear system works. Visits "
        "last about an hour, include a demonstration on a stand and end with a short quiz. Each "
        "group is limited to twelve pupils with two adults, and sturdy shoes are required. "
        "Pupils may turn the pedals and watch the chain move between sprockets, but only a "
        "mechanic handles the cutting tools. A printed worksheet is given to every child to "
        "take home and finish, with drawings of a wheel, a brake and a bell to colour in "
        "while the others take their turn at the stand.",
    ],
]


def wrap_page(paragraphs: list[str]) -> list[str]:
    """Wrap paragraphs into page lines without ever splitting a word."""
    return [
        line
        for paragraph in paragraphs
        for line in textwrap.wrap(
            paragraph, width=85, break_long_words=False, break_on_hyphens=False
        )
    ]


if __name__ == "__main__":
    pages = [wrap_page(page) for page in SMOKE_PAGES]
    assert all(len(lines) <= 42 for lines in pages), "a page would overflow"
    make_pdf(pages).write(Path(__file__).with_name("smoke.pdf"))
