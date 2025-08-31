package org.example.ml.k_means_clustering;

import org.apache.log4j.Level;
import org.apache.log4j.Logger;
import org.apache.spark.ml.clustering.KMeans;
import org.apache.spark.ml.clustering.KMeansModel;
import org.apache.spark.ml.feature.OneHotEncoderEstimator;
import org.apache.spark.ml.feature.StringIndexer;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.ml.linalg.Vector;
import org.apache.spark.ml.regression.LinearRegression;
import org.apache.spark.ml.regression.LinearRegressionModel;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;

import java.util.Arrays;

import static org.apache.spark.sql.functions.col;

/*

 */
public class GymCompetitorsMode {

  public static void main(String[] args) {

    Logger.getLogger("org.apache").setLevel(Level.WARN);
    SparkSession spark = SparkSession
       .builder()
       .appName("Java Spark ML basic-GymCompetitors")
       .master("local[*]")
       .getOrCreate();

    Dataset<Row> ds = spark.read().option("header", true).option("inferSchema", "true")
       .csv("src/main/resources/GymCompetition.csv");
    ds.show();
    ds.printSchema();

    // Indexing non-numeric column  - Gender
    ds = new StringIndexer().setInputCol("Gender").setOutputCol("GenderIndex").fit(ds).transform(ds);

    ds = new OneHotEncoderEstimator().setInputCols(new String[]{"GenderIndex"})
       .setOutputCols(new String[]{"GenderVector"}).fit(ds).transform(ds);

    ds = new VectorAssembler()
       .setInputCols(new String[]{"Age", "Height", "Weight", "GenderVector", "NoOfReps"})
       .setOutputCol("features").transform(ds);

    ds.show();

    Dataset<Row> modelInputData = ds.select(col("features"));

    KMeans kMeans = new KMeans().setK(5);
    KMeansModel kMeansModel = kMeans.fit(modelInputData);

    Dataset<Row> predictions = kMeansModel.transform(modelInputData);
    predictions.show();

    Vector[] vectors = kMeansModel.clusterCenters();
    Arrays.stream(vectors).forEach(System.out::println);

    predictions.groupBy("prediction").count().show();

    System.out.println("SSE is: " + kMeansModel.computeCost(modelInputData));
  }
}
