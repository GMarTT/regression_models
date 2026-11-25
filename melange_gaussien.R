library(HDclassif)
library(tidyverse)
library(mclust)

# import data
data(crabs)
summary(crabs)
dat <- crabs[,4:ncol(crabs)]

# choix du modèle et nombre de classes
res.BIC <- mclust::mclustBIC(dat, verbose = TRUE)
plot(res.BIC)
which.max(res.BIC)

# construction de la classif
mod <- mclust::Mclust(dat, x = res.BIC)
summary(mod)
table(mod$classification)
#estimation des µ et sigma
mod$parameters
#probabilité d'appartenir à chaque classe
mod$z

# avec deux classes pour prédire la couleur
mod2 <- mclust::Mclust(dat, G = 2)
summary(mod2)

df <- crabs %>% 
  dplyr::mutate(class = mod2$classification, 
                proba.1 = mod2$z[, 1],
                proba.2 = mod2$z[, 2])

table(df$sp, df$class)

df %>% 
  tidyr::pivot_longer(!c("sp", "sex", "class"), 
                      names_to = "variable", 
                      values_to = "value") %>%
  ggplot(aes(x = sp, y = value, col = sp))+
  geom_boxplot(outlier.shape = NA)+
  geom_jitter(alpha = 0.6, size = 1.2)+
  facet_wrap(~ variable, scale = "free")+
  theme_bw()+
  scale_color_brewer(palette = "Dark2")

  
  