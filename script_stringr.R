library(tidyverse)

clients <- c(
  "  Alice Dupont  ",
  "BOB MARTIN",
  "charlie.durand@gmail.com",
  "DUPONT_Jean_2024",
  "marie-pierre.leclerc",
  "  Paul Bernard  "
)

?stringr::str_trim

# Supprimer les espaces et convertir en majuscule/minuscule

clients %>% 
  stringr::str_trim("both") %>% 
  stringr::str_to_lower()

clients %>% 
  stringr::str_trim("both") %>% 
  stringr::str_to_upper()

# rechercher des motifs (ex:@)

clients %>% stringr::str_detect("@")
clients %>% stringr::str_detect("\\.")

# recherche le nombre de _ dans chaque chaine de caracter

clients %>% stringr::str_count("_")

# le nombre de voyelles 

clients %>%
  stringr::str_to_lower() %>% 
  stringr::str_count("[aeiou]")

# remplacer un character par un autre

stringr::str_replace_all(
  "Jean_Dupont_2024",
  "_",
  " "
)

# Récupérer les noms et prénons des gens en minuscule

clients2 <- clients %>%
  stringr::str_trim("both") %>% 
  stringr::str_to_lower() %>% 
  stringr::str_replace_all("_", " ") %>% 
  stringr::str_remove("@gmail\\.com$") %>% 
  stringr::str_remove(" 2024") %>% 
  stringr::str_replace("\\.", " ") %>% 
  stringr::str_to_title()

# récupérer les adresses mails
clients[which(!is.na(stringr::str_extract(clients, "@gmail\\.com$")))]
stringr::str_extract(
  clients,
  "[[:alnum:]._%+-]+@gmail\\.com$"
)

# extraire les noms et prénoms

noms <- c(
  "jean dupont",
  "marie martin",
  "paul bernard",
  "sophie durand"
)

#noms <- noms %>% stringr::str_to_title()

stringr::str_extract(noms, "\\b[a-z]{1,10}\\b")

df_noms <- stringr::str_extract_all(noms, "\\b[a-z]+\\b", simplify = TRUE) %>% 
  as.data.frame() %>% 
  dplyr::rename("Prenom" = "V1", "Nom" = "V2") %>% 
  dplyr::mutate(dplyr::across(everything(), 
                              stringr::str_to_title))

df_noms$Prenom <- stringr::str_to_title(df_noms$Prenom)
df_noms$Nom <- stringr::str_to_title(df_noms$Nom)

df_noms
