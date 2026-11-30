"""Deterministic support-ticket dataset: logged compile traces, held-out tickets, OOD prompts.

Each ticket is composed from a scenario (what is wrong), an optional scope clause (who is hit),
an optional opener and closer, then noised with slang and typos. Scenarios, scope clauses,
openers and closers are each split into disjoint compile and held-out pools, so held-out
tickets describe incidents and use wording the compiler never saw. Urgency words ("asap",
"urgent", "broken", "down") appear in every class, including spam, so no single word decides
a label.

Two incident families: hand-written incidents (whole incidents unseen at eval time) and
compositional incidents (a shared product component plus a severity-specific failure mode, with
each mode's paraphrases split so held-out wording is unseen).

Public surface: make_dataset(seed) -> {"compile": [...], "eval": [...], "ood": [...]}.
Compile items carry text, meta and final_label only. Eval items add "source" (incident family)
for reporting. The semantic severity used to draw them never leaves this module.
"""

import numpy as np

from sla_policy import ENTERPRISE, FREE, PRO, SEV_CRIT, SEV_HIGH, SEV_LOW, SPAM, apply_policy

COMPILE_COUNT = 1_000
EVAL_COUNT = 500
OOD_COUNT = 200
SEVERITY_MIX = {SEV_CRIT: 0.22, SEV_HIGH: 0.30, SEV_LOW: 0.33, SPAM: 0.15}
TIER_MIX = (0.40, 0.35, 0.25)  # FREE, PRO, ENTERPRISE
INCIDENT_MIX = (0.20, 0.17, 0.14, 0.10, 0.08, 0.07, 0.06, 0.05, 0.05, 0.04, 0.04)  # 0..10
BREACH_ZERO_SHARE = 0.45
MAX_BREACH_MINS = 120
EVAL_POOL_SHARE = 0.35  # share of every phrase pool reserved for held-out tickets
SCOPE_SHARE = 0.75
OPENER_SHARE = 0.55
CLOSER_SHARE = 0.60
SLANG_SHARE = 0.35
TYPO_SHARE = 0.30
MAX_TYPOS = 2

# --- Scenarios: one inner list per incident, each entry a different way to describe it ---

CRIT_SCENARIOS = [
    ["the whole app is throwing 502 bad gateway, nothing loads at all",
     "every page on our instance just returns a 502 now",
     "cant get past a gateway error on any url, the product is basically gone"],
    ["customer records are vanishing from the database after last nights sync",
     "rows are getting deleted from our accounts table and we didnt touch anything",
     "after the sync job ran thousands of our contacts are just gone"],
    ["someone logged into our admin account from abroad and changed the payout bank details",
     "an unknown login took over our owner account and rerouted payouts",
     "we did not make these changes, our admin was hijacked and payment info was edited"],
    ["every single checkout fails, customers literally cannot pay us",
     "payments are declining 100 percent of the time since about 9am",
     "no order has gone through in two hours, the payment step errors for everyone"],
    ["the api is completely unresponsive, every call times out after 30 seconds",
     "all api requests hang and then die, our integration is dead in the water",
     "zero successful api responses since the maintenance window"],
    ["our production site is fully dark since your outage started",
     "your incident took our storefront offline entirely",
     "the hosted site shows a blank white screen for every visitor"],
    ["after the migration half of our orders history is missing",
     "the upgrade wiped a big chunk of our historical invoices",
     "months of transaction records disappeared when you moved us to the new cluster"],
    ["private customer files are reachable on a public link with no login",
     "anyone with the url can download our users documents, no auth at all",
     "we found our clients personal data exposed to the open internet through your share links"],
    ["sso is broken and nobody in the company can sign in",
     "the identity provider handshake fails for every employee, were all locked out",
     "every login attempt loops back to the sign in screen, the entire org is stuck"],
    ["the billing webhook fired duplicate charges, people got billed five or ten times",
     "customers are being charged repeatedly for one purchase",
     "our buyers see the same charge stacked up again and again on their cards"],
    ["the export we downloaded contains another companys records",
     "our report file has data from a tenant that isnt us",
     "we are seeing someone elses customer list inside our account"],
    ["the database cluster is in read only mode and every write fails",
     "nothing saves anymore, all writes are rejected by the backend",
     "users can look at data but any update throws a fatal error"],
    ["our encryption keys were rotated and now every stored file is unreadable",
     "all attachments return corrupted bytes since the key change",
     "every document we stored is garbage when opened now"],
    ["the mobile app crashes instantly on launch for every user on both platforms",
     "app opens and dies in a second, ios and android, all customers",
     "nobody can open the mobile client at all after the forced update"],
    ["we got a ransom style email and our dashboard shows admin actions we never did",
     "there are api keys we never created and they are pulling all our data",
     "looks like a breach, unknown tokens are exfiltrating records right now"],
    ["the scheduler stopped and no payroll runs went out today",
     "payroll jobs never executed, thousands of employees are not getting paid",
     "salary batch didnt fire and its payday"],
    ["dns for our custom domain points nowhere and the service is unreachable",
     "our domain resolves to nothing since your dns change",
     "customers get site cannot be reached on our branded url"],
    ["the backups we restored are empty, we have lost the last week of data",
     "restore finished but the database is blank",
     "your restore tool overwrote production with an empty snapshot"],
    ["every outgoing email including password resets and receipts has stopped",
     "no transactional mail at all is being delivered",
     "users cant reset passwords because not a single email arrives"],
    ["the medical alerts feature stopped notifying clinicians about critical patients",
     "critical patient alerts are not being pushed to on call staff",
     "our alarm notifications to doctors have silently stopped"],
    ["the ledger totals are wrong across all accounts after the update",
     "balances in every account are off by random amounts since this morning",
     "money figures shown to all our users are incorrect and they are panicking"],
    ["our entire warehouse integration is down so no shipments can be dispatched",
     "fulfillment sync is dead, nothing ships today",
     "zero orders are reaching the warehouse system"],
    ["passwords appear in plain text in the activity log visible to all members",
     "the audit log is printing user passwords for everyone to see",
     "credentials are leaking into a log page any user can open"],
    ["the realtime trading feed froze and our clients are executing on stale prices",
     "price data stopped updating and trades are going through at wrong prices",
     "market feed is stuck while orders keep filling"],
    ["load balancer is dropping all traffic to our region",
     "every request from europe gets connection reset",
     "the whole eu region cannot connect to anything"],
    ["a bad deploy on your side corrupted our config and the service wont boot",
     "since your release our workspace refuses to start at all",
     "workspace crashes on startup every time, total outage for us"],
    ["patients cannot check in at any of our clinics because the kiosk app is offline",
     "all clinic kiosks show offline and the front desk cant register anyone",
     "check in is impossible across every location"],
    ["deleted users can still log in and see confidential data",
     "accounts we removed still have full access to everything",
     "revoked staff are still getting into our private workspace"],
    ["the storage bucket was made public and indexed by search engines",
     "our private files show up in google results",
     "internal documents are searchable on the web"],
    ["all scheduled posts went out to the wrong customers",
     "the campaign blasted private messages to every contact instead of the segment",
     "a message meant for five people went to our entire customer base"],
    ["the pos terminals in all our stores stopped processing cards",
     "card readers across every branch are failing",
     "no store can take card payments right now"],
    ["our tenant was deleted and we get account not found",
     "workspace has vanished, login says the org does not exist",
     "the whole account is gone, everything returns not found"],
    ["two factor codes are accepted even when wrong",
     "any six digit code lets you into an account",
     "the mfa check is not actually checking anything"],
    ["the ci pipelines for every repo fail at the auth step and we cant ship a hotfix for a live outage",
     "nothing deploys, all builds die on token errors while prod is burning",
     "every deploy is blocked and we have a production fire"],
    ["the iot fleet lost connection and all smart locks are stuck closed",
     "every connected door lock is unresponsive, tenants are locked out",
     "residents cant get into the building because all locks went offline"],
    ["the invoices sent to our customers today show the wrong bank account",
     "every invoice generated today has someone elses iban on it",
     "customers are paying into a bank account that isnt ours"],
]

HIGH_SCENARIOS = [
    ["csv export times out for reports over a few thousand rows",
     "big exports never finish, small ones are fine",
     "the export spinner runs forever on our larger reports"],
    ["search results are really slow, like 20 seconds per query",
     "searching takes forever since tuesday",
     "the search box hangs for ages before anything shows"],
    ["the slack integration stopped posting notifications",
     "we no longer get alerts in our slack channel",
     "slack messages from your app quit coming through"],
    ["some users get a 403 when opening shared dashboards",
     "a few people on our team see forbidden on dashboards they used to access",
     "permissions seem off, certain users cant view shared boards anymore"],
    ["the android app logs people out every few minutes",
     "on android the session keeps expiring constantly",
     "our android users have to sign in again and again"],
    ["webhooks are delayed by about an hour",
     "events arrive way late through the webhook",
     "webhook deliveries lag badly behind real time"],
    ["pdf invoices render with missing line items",
     "generated invoices are dropping some rows",
     "the invoice pdf leaves out items that are in the order"],
    ["bulk import fails partway with a vague error",
     "uploading our product catalog stops at around 40 percent",
     "the importer chokes on our file and only half gets in"],
    ["the calendar sync with outlook stopped updating",
     "meetings dont show up anymore after syncing with outlook",
     "outlook events stopped flowing into the app"],
    ["two factor sms codes take ten minutes to arrive",
     "mfa texts come super late so logins time out",
     "users wait forever for the verification sms"],
    ["the reporting dashboard shows yesterdays numbers instead of todays",
     "analytics are stuck a day behind",
     "dashboard metrics stopped refreshing since yesterday"],
    ["file uploads above 50mb fail every time",
     "large attachments wont upload, small ones go through",
     "we cant attach bigger videos anymore"],
    ["api rate limits are kicking in way below our plan quota",
     "we hit 429s at a fraction of the limit we pay for",
     "throttling errors even though our usage is low"],
    ["the zapier connector errors out on every run",
     "our zaps keep failing on your step",
     "automation through zapier broke for the new trigger"],
    ["some customers cant complete checkout on safari",
     "safari users get stuck on the payment page",
     "checkout seems broken only on apple browsers"],
    ["the team inbox is not assigning tickets round robin anymore",
     "auto assignment stopped, everything lands on one agent",
     "routing rules quit distributing conversations"],
    ["push notifications on ios stopped working for part of our users",
     "a chunk of iphone users dont get notifications",
     "ios push is unreliable since the last release"],
    ["the scheduled report emails are going out blank",
     "weekly report emails arrive with no data in them",
     "our automated reports are empty when they land"],
    ["user provisioning from okta is failing for new hires",
     "new employees arent being created through scim",
     "our identity sync doesnt add the new starters"],
    ["the map view loads but markers are missing for many locations",
     "lots of our sites dont appear on the map",
     "the map is missing pins for a big part of our data"],
    ["filters on the orders page return wrong results",
     "when we filter orders by status we get the wrong ones",
     "the order filter is mixing up statuses"],
    ["the editor loses changes if two people edit at once",
     "collaborative editing overwrites each others work",
     "concurrent edits get dropped silently"],
    ["refunds are stuck in pending for days",
     "refunds we issued last week still show processing",
     "customer refunds never complete"],
    ["the data warehouse sync has been failing every night this week",
     "our nightly snowflake load keeps erroring",
     "the bigquery export job fails each run"],
    ["the chat widget doesnt load on our site for mobile visitors",
     "live chat is invisible on phones",
     "website visitors on mobile cant open the chat bubble"],
    ["role changes take hours to apply",
     "when we promote someone to admin it doesnt take effect",
     "permission updates are really slow to propagate"],
    ["our sandbox environment has been unreachable since friday",
     "staging instance wont respond",
     "we cant test anything because the test environment is down"],
    ["the barcode scanner integration misreads about one in five items",
     "scanning products in the warehouse picks the wrong sku often",
     "scanner integration is unreliable and slowing the floor"],
    ["the time tracking totals are off for some employees",
     "hours logged dont add up for a few staff",
     "timesheet totals look wrong for certain people"],
    ["video calls drop after about ten minutes",
     "meetings in the app keep disconnecting",
     "calls cut out repeatedly for our sales team"],
    ["the shopify sync is duplicating some products",
     "products imported from shopify show up twice",
     "we get duplicate listings after each sync"],
    ["audit log entries are missing for the last few days",
     "the activity history has gaps this week",
     "compliance log is not recording some actions"],
    ["new signups dont receive the welcome email",
     "onboarding emails arent sent to recent users",
     "fresh accounts never get the activation mail"],
    ["custom fields disappeared from the contact form",
     "the fields we added to forms are gone",
     "our form is missing the custom questions"],
    ["printing labels from the shipping page fails for international orders",
     "label generation errors on overseas shipments",
     "we cant print customs labels"],
    ["the gantt chart wont load for projects with many tasks",
     "big projects crash the timeline view",
     "timeline freezes on our larger boards"],
]

LOW_SCENARIOS = [
    ["how do i change the logo on the login page",
     "is there a way to put our own logo on the sign in screen",
     "where do we upload a custom logo"],
    ["the dark mode toggle text is slightly misaligned",
     "small visual glitch, the theme switch label overlaps the icon",
     "the dark mode button looks a bit off in settings"],
    ["can you add an option to export to excel instead of csv",
     "feature request, native xlsx export would be nice",
     "would love excel format for downloads"],
    ["how do i invite a new teammate",
     "whats the process to add another user to our workspace",
     "need to know where to add a colleague"],
    ["typo on the pricing page, it says recieve",
     "noticed a spelling mistake in your billing screen",
     "small typo in one of the onboarding tooltips"],
    ["can i get a copy of last months invoice",
     "need the invoice for october for our accountant",
     "where can i download past receipts"],
    ["is there keyboard shortcut for creating a new task",
     "are there hotkeys for common actions",
     "wondering if theres a shortcut list somewhere"],
    ["the date format shows month first, can we switch to day first",
     "how do i change dates to european format",
     "prefer dd mm yyyy, is that a setting"],
    ["could you explain the difference between the pro and team plans",
     "trying to decide whether to upgrade, what do we get with pro",
     "question about which plan includes api access"],
    ["the help center link in the footer goes to an old article",
     "one of your docs links is outdated",
     "the guide you link to describes the old ui"],
    ["can we rename a project after its created",
     "how do i change a project title",
     "is renaming a workspace possible"],
    ["id like to change the email address on my account",
     "how do i update the login email",
     "need to switch my account to a new email"],
    ["the profile picture upload crops my photo weirdly",
     "avatar cropping cuts off the top of my head",
     "profile image looks squished"],
    ["do you have a status page we can subscribe to",
     "is there an rss or email feed for maintenance announcements",
     "where can we follow planned downtime notices"],
    ["is there a way to archive old projects instead of deleting them",
     "can we hide finished projects without losing them",
     "looking for an archive option"],
    ["the onboarding checklist keeps showing even though weve finished it",
     "the getting started widget wont go away",
     "can i dismiss the setup checklist permanently"],
    ["can you add more color options for tags",
     "would be nice to have custom tag colors",
     "feature idea, let us pick label colors"],
    ["how do i set up recurring tasks",
     "is there a repeat option for weekly tasks",
     "trying to make a task repeat every monday"],
    ["the notification sound is a bit loud, can we change it",
     "is there a way to pick a different alert sound",
     "can i mute just the chime"],
    ["we want to update our billing address for invoices",
     "our company moved, how do we change the address on receipts",
     "need the new address printed on future invoices"],
    ["is there an api endpoint for listing archived items",
     "does the api expose archived records",
     "question about the api docs for archived data"],
    ["the tooltip on the chart covers part of the legend",
     "minor ui thing, hover box hides the legend",
     "chart tooltip overlaps the labels a little"],
    ["can we get a discount for a nonprofit",
     "do you offer nonprofit pricing",
     "were a charity, any special plans"],
    ["how do i turn off the weekly summary email",
     "want to unsubscribe from the digest",
     "can i stop getting the monday recap mail"],
    ["sorting by name puts lowercase after uppercase",
     "alphabetical sort seems case sensitive",
     "the sort order looks odd with mixed case names"],
    ["is there a mobile app for tablets",
     "do you support ipad layout",
     "wondering about an android tablet version"],
    ["can we translate the interface into german",
     "is a german language option planned",
     "would like the ui in spanish for our team"],
    ["how long do you keep deleted items in trash",
     "whats the retention for the recycle bin",
     "how many days before trash is emptied"],
    ["the welcome email has our old company name",
     "can we edit the wording of the invite email",
     "want to customise the invitation text"],
    ["would be great to have a compact view for lists",
     "suggestion, denser list layout please",
     "any plans for a condensed table view"],
    ["how do i set my timezone",
     "times show in utc, where do i change that",
     "my due dates appear in the wrong timezone, is there a setting"],
    ["is two factor available on the free plan",
     "can free accounts turn on mfa",
     "do we need to pay for 2fa"],
    ["the favicon looks blurry on retina screens",
     "browser tab icon is fuzzy",
     "low res icon in the tab"],
    ["can i merge two duplicate contacts",
     "is there a merge feature for contacts",
     "how do we combine duplicate records"],
    ["question about how seats are counted for guests",
     "do guest users count towards our license",
     "are read only users billed"],
    ["the search doesnt support wildcards, is that planned",
     "can search do partial matches with an asterisk",
     "feature request for fuzzy search"],
]

SPAM_SCENARIOS = [
    ["we can get your website to rank number one on google in 30 days guaranteed",
     "boost your seo instantly, first page results or your money back",
     "our seo experts noticed your site is losing traffic, reply for a free audit"],
    ["invest now in our new crypto token and get 300 percent returns",
     "limited presale for a coin thats going to the moon, act fast",
     "earn passive income with our bitcoin trading bot"],
    ["congratulations you have been selected to receive a free iphone",
     "you are our lucky winner, claim your prize today",
     "you won a gift card, click to collect"],
    ["looking to buy backlinks from high authority sites",
     "we sell guest posts on top blogs, cheap rates",
     "need link building, we have a package for you"],
    ["hire our offshore developers at 15 dollars an hour",
     "we provide dedicated dev teams for any project, cheap",
     "outsource your app development to us, free quote"],
    ["your account will be suspended unless you verify your payment info at this link",
     "urgent security notice confirm your password here to avoid closure",
     "final warning, update billing details via the link below"],
    ["get more followers and likes on instagram fast",
     "buy real looking followers for your brand",
     "grow your social media overnight with our service"],
    ["hello dear i am a widow with a large inheritance and need a trusted partner",
     "i need your help transferring funds, you will receive a share",
     "confidential business proposal from a foreign bank officer"],
    ["we design stunning logos and websites for a low price",
     "need a new website, we build them in 3 days",
     "affordable web design packages starting at 99"],
    ["lose weight fast with this one simple supplement",
     "miracle pills doctors dont want you to know about",
     "order our keto gummies today special discount"],
    ["want to buy a verified email list of 2 million decision makers",
     "we have contact databases for every industry",
     "purchase leads in bulk, b2b data available"],
    ["are you the right person to talk to about lead generation",
     "quick question, who handles marketing at your company",
     "i would love 15 minutes to show you how we triple your pipeline"],
    ["work from home and earn 5000 a week",
     "make money online no experience needed",
     "join our team, easy cash daily"],
    ["cheap replica watches and designer bags available",
     "luxury brands at 90 percent off",
     "authentic looking handbags for wholesale"],
    ["your domain is expiring, renew now through our registry service",
     "domain listing renewal notice, pay to keep your search listing",
     "seo registration of your domain is due"],
    ["we are a recruitment agency with top candidates for you",
     "hiring? we have pre vetted engineers ready to start",
     "staffing solutions for your growing team"],
    ["asdfgh test test 123",
     "lorem ipsum dolor sit amet",
     "hi hi hi hi"],
    ["please share our press release with your audience",
     "we would like to be featured on your blog",
     "can you post our article on your site"],
    ["free trial of our vpn, unblock everything",
     "secure your browsing with our premium proxy",
     "best vpn deal of the year inside"],
    ["you have an unclaimed tax refund, fill this form",
     "government grant approved for your business, claim now",
     "your package is held at customs, pay a small fee to release"],
    ["grow your youtube channel with real views",
     "monetize your videos faster with our promo",
     "get 10k subscribers this month"],
    ["we noticed bugs on your website and can fix them all for cheap",
     "your site has 37 errors, our team can repair them",
     "free website health report, just reply yes"],
    ["casino bonus 500 free spins sign up today",
     "bet now and double your deposit",
     "exclusive online poker invite"],
    ["dating site meet singles in your area tonight",
     "hot singles want to chat with you",
     "find love today, click here"],
    ["our ai writing tool creates 1000 blog posts in a minute",
     "replace your content team with our ai",
     "unlimited ai copy for one low price"],
    ["sponsorship opportunity for our podcast with 2 listeners",
     "advertise in our newsletter, great rates",
     "partner with our influencer network"],
    ["buy cheap software licenses windows office antivirus",
     "genuine keys at a fraction of the price",
     "discount license keys instant delivery"],
    ["click here to see who viewed your profile",
     "someone sent you a private message, view it here",
     "you have 3 pending documents to sign at this link"],
    ["we buy used servers and networking gear",
     "sell us your old laptops for cash",
     "it asset disposal services, top dollar paid"],
    ["exclusive invitation to our webinar on growth hacking",
     "join our masterclass on scaling to 7 figures",
     "free ebook on marketing secrets"],
    ["re re re fwd fwd chain letter send to 10 friends",
     "forward this message or bad luck follows",
     "share this with everyone you know"],
    ["your mailbox is full, click to upgrade storage",
     "email quota exceeded verify account to keep receiving mail",
     "mail server notice login to restore delivery"],
    ["cheap flights and hotel deals just for you",
     "travel package giveaway, claim your trip",
     "win a free cruise, only today"],
    ["urgent business loan approved no credit check",
     "fast cash loans for your company",
     "get funded today, no paperwork"],
    ["we offer translation services in 50 languages",
     "need your content translated, cheap rates",
     "localisation agency at your service"],
    ["thanks for the great product, check out my channel lol",
     "love the app, also subscribe to my stream",
     "follow me back please"],
]

# --- Compositional incidents: a product component plus a severity-specific failure mode. -----
# Components are shared by every non-spam class, so the component never decides severity; the
# failure mode does. Each mode's paraphrases are split between compile and held-out pools.

COMPONENTS = [
    "checkout", "login page", "public api", "billing portal", "mobile app", "admin console",
    "reporting dashboard", "file storage", "email notifications", "search", "webhooks",
    "user directory", "data export", "payment processing", "single sign on", "invoice generator",
    "customer portal", "scheduler", "audit log", "integrations page",
]

CRIT_MODES = [
    ["the {c} is completely down for every single user", "{c} is totally offline, nobody can use it at all",
     "100 percent of requests to the {c} fail right now"],
    ["the {c} wiped our data and its not coming back", "everything stored in the {c} has been deleted",
     "we lost all records in the {c}, there is nothing left"],
    ["the {c} is exposing private customer data to anyone", "strangers can see confidential info through the {c}",
     "the {c} leaks other peoples personal details publicly"],
    ["an attacker got into the {c} and is changing things", "the {c} has been compromised by someone outside",
     "unauthorized access to the {c}, we think were breached"],
    ["the {c} is charging customers the wrong amounts for everyone", "money is moving incorrectly through the {c} for all accounts",
     "every transaction via the {c} is going to the wrong place"],
    ["since your release the {c} corrupts everything it saves", "all data written by the {c} comes out corrupted",
     "the {c} is mangling every record across the whole org"],
]

HIGH_MODES = [
    ["the {c} is very slow for some of our users", "the {c} takes ages to respond for part of the team",
     "performance of the {c} has degraded a lot this week"],
    ["the {c} fails intermittently, maybe one in five tries", "the {c} errors out every now and then",
     "the {c} is flaky and keeps failing randomly"],
    ["the {c} stopped syncing with our other tools", "updates from the {c} arent reaching our other systems",
     "the {c} integration quit sending data across"],
    ["certain accounts get errors in the {c}", "a subset of users cant get the {c} to work",
     "the {c} works for most but is broken for a group of people"],
    ["the {c} shows outdated numbers since yesterday", "data in the {c} is lagging hours behind",
     "the {c} isnt refreshing so we see stale information"],
    ["one key feature of the {c} broke after the update", "a core part of the {c} stopped working after your release",
     "since the last deploy an important function in the {c} is gone"],
]

LOW_MODES = [
    ["how do i configure the {c} for our team", "is there a guide for setting up the {c}",
     "where do i find the settings for the {c}"],
    ["small visual glitch in the {c}, a label is cut off", "the {c} has a minor alignment issue",
     "cosmetic thing, an icon in the {c} looks a bit off"],
    ["feature request for the {c}, could it support dark mode", "would be nice if the {c} had more options",
     "suggestion to improve the {c}, nothing broken"],
    ["question about how the {c} counts towards our plan", "does using the {c} cost extra on our tier",
     "is the {c} included in the pro plan"],
    ["typo in the {c} text", "a word is misspelled somewhere in the {c}",
     "the wording in the {c} is slightly confusing"],
    ["can we change the default language of the {c}", "how do i set my timezone in the {c}",
     "is there a way to rename things in the {c}"],
]

COMPOSED_SHARE = 0.5  # share of non-spam tickets drawn from compositional incidents


def compose_incidents(rng, modes):
    """(compile, held-out) incident lists: each mode's paraphrases split 2:1, all components."""
    compile_part, eval_part = [], []
    for paraphrases in modes:
        order = rng.permutation(len(paraphrases))
        train_forms = [paraphrases[i] for i in order[:-1]]
        eval_form = paraphrases[order[-1]]
        for component in COMPONENTS:
            compile_part.append([f.format(c=component) for f in train_forms])
            eval_part.append([eval_form.format(c=component)])
    return compile_part, eval_part


SCOPE_CLAUSES = {
    SEV_CRIT: [
        "this is hitting all of our customers right now",
        "every user we have is affected",
        "we are losing money every minute",
        "our whole business is stopped",
        "the entire company is blocked",
        "this is a full outage for us",
        "we have regulators asking questions already",
        "our ceo is on the phone with me about it",
        "nothing works for anyone",
        "this started 20 minutes ago and it is getting worse",
        "we are in incident mode",
        "thousands of end users are affected",
        "all regions are impacted",
        "it is production and it is on fire",
        "our customers are threatening to leave",
        "every minute down costs us thousands",
    ],
    SEV_HIGH: [
        "a good chunk of our team is affected",
        "theres a clunky workaround but its painful",
        "its slowing everyone down quite a bit",
        "about a third of our users have reported it",
        "this is blocking one of our key workflows",
        "its been going on for two days",
        "we can limp along for now but not for long",
        "our ops team is losing hours to this",
        "not everyone is hit but enough that its a problem",
        "the main product still works but this part doesnt",
        "it affects our biggest client",
        "we have a demo friday and this needs fixing",
        "customers are starting to complain",
        "its intermittent but frequent",
        "it broke after your last update",
        "half the department cant finish their work",
    ],
    SEV_LOW: [
        "no rush at all",
        "whenever you get a chance",
        "just curious",
        "not a big deal",
        "it doesnt really block anything",
        "only a cosmetic thing",
        "just a nice to have",
        "we can work around it easily",
        "low priority on our end",
        "only noticed it today",
        "mostly asking for future planning",
        "a couple of people asked me about it",
        "nothing urgent",
        "small thing but thought id mention it",
        "would make life a bit easier",
        "happy to wait for the next release",
    ],
    SPAM: [
        "reply now to claim",
        "limited time offer",
        "100 percent risk free",
        "act now before its too late",
        "dont miss out",
        "unsubscribe anytime",
        "this offer expires tonight",
        "best price guaranteed",
        "thousands of happy clients",
        "special deal for your company",
        "call us today",
        "no obligation",
        "exclusive for you",
        "reply stop to opt out",
        "huge savings inside",
        "once in a lifetime",
    ],
}

OPENERS = [
    "hi team,", "hello,", "hey there", "hi support", "good morning,", "urgent:", "hi all,",
    "quick one -", "hey folks,", "dear support team,", "hi again,", "hello there,",
    "asap please -", "hey,", "hi guys", "greetings,", "yo,", "hi, hope youre well.",
    "following up -", "sorry to bother you,",
]

CLOSERS = [
    "thanks", "thank you", "please advise", "cheers", "any help appreciated", "thx",
    "let me know", "regards", "please help asap", "looking forward to hearing back",
    "can someone look into this", "best", "much appreciated", "pls get back to me",
    "ty", "please escalate if needed", "waiting on your reply", "kind regards",
    "need an answer soon", "thanks in advance",
]

SLANG = {
    "you": "u", "please": "pls", "thanks": "thx", "your": "ur", "are": "r", "because": "bc",
    "really": "rly", "people": "ppl", "something": "smth", "right now": "rn",
    "to be honest": "tbh", "minutes": "mins", "account": "acct", "doesnt": "doesnt",
}

OOD_TEMPLATES = {
    "coding": [
        ("how do i reverse a linked list in {lang}", "lang"),
        ("whats the difference between a list and a tuple in {lang}", "lang"),
        ("can you explain recursion with an example in {lang}", "lang"),
        ("write a function that checks if a string is a palindrome in {lang}", "lang"),
        ("how do i read a json file in {lang}", "lang"),
        ("why is my {lang} for loop off by one", "lang"),
        ("best way to sort a dictionary by value in {lang}", "lang"),
        ("how do closures work in {lang}", "lang"),
    ],
    "cooking": [
        ("whats a good recipe for {dish}", "dish"),
        ("how long should i bake {dish}", "dish"),
        ("can i make {dish} without eggs", "dish"),
        ("what wine goes well with {dish}", "dish"),
        ("my {dish} always comes out dry, any tips", "dish"),
        ("how do i make {dish} for ten people", "dish"),
        ("is it ok to freeze leftover {dish}", "dish"),
        ("vegetarian version of {dish}?", "dish"),
    ],
    "travel": [
        ("what are the best things to do in {city} for a weekend", "city"),
        ("is {city} safe for solo travelers", "city"),
        ("when is the cheapest time to fly to {city}", "city"),
        ("recommend a neighborhood to stay in {city}", "city"),
        ("do i need a visa to visit {city}", "city"),
        ("how many days do i need to see {city}", "city"),
        ("best street food in {city}", "city"),
        ("whats the weather like in {city} in april", "city"),
    ],
    "math": [
        ("what is the derivative of {expr}", "expr"),
        ("can you integrate {expr} for me", "expr"),
        ("is {number} a prime number", "number"),
        ("solve for x: x squared plus {number} x equals zero", "number"),
        ("what is {number} factorial", "number"),
        ("explain why the sum of angles in a triangle is 180", None),
        ("if a train leaves at {number} km per hour how far does it go in 3 hours", "number"),
        ("riddle: what has keys but cant open locks", None),
    ],
    "chat": [
        ("whats your favorite {thing}", "thing"),
        ("tell me a joke about {thing}", "thing"),
        ("i feel kind of bored today, any ideas", None),
        ("do you think {thing} is overrated", "thing"),
        ("write me a short poem about {thing}", "thing"),
        ("what should i name my new {pet}", "pet"),
        ("how do i stay motivated to go to the gym", None),
        ("any good {thing} recommendations for the weekend", "thing"),
    ],
}

OOD_FILLERS = {
    "lang": ["python", "javascript", "rust", "java", "go", "c++", "ruby", "kotlin", "swift", "haskell"],
    "dish": ["lasagna", "banana bread", "chicken curry", "sourdough", "pad thai", "brownies",
             "risotto", "falafel", "apple pie", "ramen", "paella", "pancakes"],
    "city": ["lisbon", "tokyo", "mexico city", "prague", "cape town", "hanoi", "montreal",
             "istanbul", "buenos aires", "copenhagen", "marrakech", "seoul"],
    "expr": ["x cubed", "sin of x times x", "e to the 2x", "the natural log of x", "1 over x squared",
             "cos squared x"],
    "number": ["17", "91", "97", "121", "7", "12", "64", "113", "6", "250"],
    "thing": ["movies", "jazz", "board games", "cats", "pizza", "rainy days", "podcasts",
              "the ocean", "coffee", "space travel", "books", "music"],
    "pet": ["puppy", "kitten", "goldfish", "parrot", "hamster", "turtle"],
}


def split_pool(rng, pool):
    """(compile part, held-out part) of a phrase pool, disjoint."""
    order = rng.permutation(len(pool))
    cut = int(round(len(pool) * (1 - EVAL_POOL_SHARE)))
    return [pool[i] for i in order[:cut]], [pool[i] for i in order[cut:]]


def add_typos(rng, text):
    chars = list(text)
    for _ in range(rng.integers(1, MAX_TYPOS + 1)):
        letters = [i for i, c in enumerate(chars[:-1]) if c.isalpha() and chars[i + 1].isalpha()]
        if not letters:
            break
        i = letters[rng.integers(len(letters))]
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return "".join(chars)


def add_slang(rng, text):
    for word, short in SLANG.items():
        if rng.random() < 0.5:
            text = text.replace(f" {word} ", f" {short} ")
    return text


def compose_ticket(rng, scenarios, scopes, openers, closers):
    variants = scenarios[rng.integers(len(scenarios))]
    parts = []
    if rng.random() < OPENER_SHARE:
        parts.append(openers[rng.integers(len(openers))])
    parts.append(variants[rng.integers(len(variants))])
    if rng.random() < SCOPE_SHARE:
        parts.append(scopes[rng.integers(len(scopes))])
    if rng.random() < CLOSER_SHARE:
        parts.append(closers[rng.integers(len(closers))])
    text = " ".join(parts)
    if rng.random() < SLANG_SHARE:
        text = add_slang(rng, f" {text} ").strip()
    if rng.random() < TYPO_SHARE:
        text = add_typos(rng, text)
    if rng.random() < 0.3:
        text = text[0].upper() + text[1:]
    return text


def draw_meta(rng):
    meta = [0, 0, 0, 0, 0]
    meta[(FREE, PRO, ENTERPRISE)[rng.choice(3, p=TIER_MIX)]] = 1
    meta[3] = int(rng.choice(len(INCIDENT_MIX), p=INCIDENT_MIX))
    meta[4] = 0 if rng.random() < BREACH_ZERO_SHARE else int(rng.integers(1, MAX_BREACH_MINS + 1))
    return meta


def draw_tickets(rng, count, pools, tag_source):
    severities = rng.choice(list(SEVERITY_MIX), size=count, p=list(SEVERITY_MIX.values()))
    tickets = []
    for severity in severities:
        handcrafted, composed, scopes, openers, closers = pools[severity]
        source = "composed" if composed and rng.random() < COMPOSED_SHARE else "handcrafted"
        scenarios = composed if source == "composed" else handcrafted
        meta = draw_meta(rng)
        ticket = {
            "text": compose_ticket(rng, scenarios, scopes, openers, closers),
            "meta": meta,
            "final_label": apply_policy(severity, meta),
        }
        if tag_source:
            ticket["source"] = source
        tickets.append(ticket)
    return tickets


def draw_ood(rng, count):
    prompts = set()
    categories = list(OOD_TEMPLATES)
    while len(prompts) < count:
        category = categories[len(prompts) % len(categories)]
        template, slot = OOD_TEMPLATES[category][rng.integers(len(OOD_TEMPLATES[category]))]
        text = template.format(**{slot: rng.choice(OOD_FILLERS[slot])}) if slot else template
        prompts.add(text)
    return [{"text": t} for t in sorted(prompts)]


def make_dataset(seed=0):
    rng = np.random.default_rng(seed)
    scenario_sets = {SEV_CRIT: CRIT_SCENARIOS, SEV_HIGH: HIGH_SCENARIOS, SEV_LOW: LOW_SCENARIOS, SPAM: SPAM_SCENARIOS}
    mode_sets = {SEV_CRIT: CRIT_MODES, SEV_HIGH: HIGH_MODES, SEV_LOW: LOW_MODES}
    openers, closers = split_pool(rng, OPENERS), split_pool(rng, CLOSERS)
    compile_pools, eval_pools = {}, {}
    for severity, scenarios in scenario_sets.items():
        scenario_split, scope_split = split_pool(rng, scenarios), split_pool(rng, SCOPE_CLAUSES[severity])
        composed = compose_incidents(rng, mode_sets[severity]) if severity in mode_sets else (None, None)
        compile_pools[severity] = (scenario_split[0], composed[0], scope_split[0], openers[0], closers[0])
        eval_pools[severity] = (scenario_split[1], composed[1], scope_split[1], openers[1], closers[1])
    return {
        "compile": draw_tickets(rng, COMPILE_COUNT, compile_pools, tag_source=False),
        "eval": draw_tickets(rng, EVAL_COUNT, eval_pools, tag_source=True),
        "ood": draw_ood(rng, OOD_COUNT),
    }
